// Ported from github.com/divergentlabsxyz/alderson at
// a50e14e5fd0a83da9aae372c83bf3b37ed9cc5ab, rust/aldersond/src/waf_lexers.rs section 4.
// Licensed under the Apache License, Version 2.0; see licenses/alderson-APACHE-2.0.txt.
// Changed: split out of one file.

//! Stage 1: linear-time lexical checks for web attacks.

use std::net::{IpAddr, Ipv4Addr};

use regex::Regex;
use regex::bytes::Regex as BytesRegex;

use super::sql_guard::{SqlGuard, floor_char_boundary, re_ascii, truncate_utf8, url_decode_twice};
use super::waf_normalize::{
    collapse_padding_runs, decode_iis_percent_u, deobfuscate_js, extract_safe_base64_peeks,
    has_percent_hex, normalize_header_val,
};

// ---------------------------------------------------------------------------
// 4. Comprehensive Linear-Time WAF Lexical Verifiers (Parity with Python v2)
// ---------------------------------------------------------------------------

pub struct WafLexers {
    // XSS
    xss_script_tag: BytesRegex,
    xss_tag_event: BytesRegex,
    xss_event_handler: BytesRegex,
    xss_active_frame_src: BytesRegex,
    xss_active_tag_sink: BytesRegex,
    xss_style_sink: BytesRegex,
    xss_obj_param: BytesRegex,
    xss_data_html: BytesRegex,
    xss_exec_call: BytesRegex,
    xss_jsfuck: BytesRegex,
    xss_ssi: BytesRegex,
    // CMDi
    cmdi_chain: BytesRegex,
    cmdi_wildcard_bin: BytesRegex,
    cmdi_shellshock: BytesRegex,
    cmdi_os_targets: BytesRegex,
    // LFI / RFI / Traversal
    lfi_sensitive: BytesRegex,
    lfi_param_trav: BytesRegex,
    lfi_bad_utf8: BytesRegex,
    lfi_header_trav: BytesRegex,
    rfi_remote_ip: BytesRegex,
    // SSTI / PHP / Java / Node / XXE / NoSQL / LDAP / SSRF / CRLF / GraphQL / Smuggling
    ssti_jndi: BytesRegex,
    php_attack: BytesRegex,
    java_attack: BytesRegex,
    node_rsc: BytesRegex,
    xxe_re: BytesRegex,
    nosql_re: BytesRegex,
    ldap_re: BytesRegex,
    url_in_val: Regex,
    ssrf_meta_host: BytesRegex,
    analytics_url_keys: BytesRegex,
    crlf_split: BytesRegex,
    mail_inj: BytesRegex,
    open_redirect: BytesRegex,
    scanner_ua: BytesRegex,
    graphql_introspect: BytesRegex,
    graphql_alias: Regex,
    smuggling_re: BytesRegex,
    path_extract: Regex,
    // Extra SQLi patterns synced from Python v2
    sqli_subquery_taut: BytesRegex,
    sqli_extra_func: BytesRegex,
    sqli_extra_stacked: BytesRegex,
    sqli_referer_search: Regex,
}

impl WafLexers {
    pub fn new() -> Self {
        Self {
            xss_script_tag: re_ascii(
                r"(?i)<\s*/?\s*(?:[a-z0-9_]+:)?script(?:\s*>|\s*/\s*>|[\s/]+(?:src|type|language|charset|nonce|async|defer|crossorigin|integrity|id|class|xmlns(?::[a-z0-9_]+)?|on[a-z]+|[a-z0-9_-]+\s*=)\b[^>]{0,200}(?:>|$)|/[^>\s]{1,32}>|\s*[\r\n])",
            ),
            xss_tag_event: re_ascii(
                r"(?i)<\s*[a-z!/][^>]{0,200}[\s/'\x22]on(?:abort|after|aux|before|begin|blur|bounce|canplay|change|click|close|composition|content|context|copy|cue|cut|dbl|drag|drop|duration|emptied|end|error|finish|focus|form|fullscreen|got|hash|input|invalid|key|language|load|lost|message|mouse|moz|offline|online|open|page|paste|pause|play|pointer|pop|progress|rate|ready|repeat|reset|resize|scroll|search|security|seek|select|show|slot|stalled|start|storage|submit|suspend|time|toggle|touch|transition|unhandled|unload|volume|waiting|webkit|wheel)[a-z]*\s*=\s*['\x22`]?\s*[a-zA-Z0-9_$\(\[\\`/\+\-!~]",
            ),
            xss_event_handler: re_ascii(
                r"(?i)(?:^|[\s/])['\x22]?\s*on(?:error|load|click|dblclick|mouseover|mouseenter|mousemove|mouseout|focus|focusin|focusout|blur|submit|toggle|animationstart|animationend|animationiteration|transitionend|transitionrun|pointerover|pointerenter|pointerdown|pointermove|beforeinput|auxclick|contextmenu|copy|cut|paste|pageshow|pagehide|hashchange|popstate|start|finish|begin|end|repeat|afterscriptexecute|beforescriptexecute|wheel|resize|scroll|unload|beforeunload|input|change|select|reset|search|invalid|drag|dragstart|drop|play|playing|canplay|ended|seeked|volumechange|ratechange)\s*=\s*['\x22`]?[a-zA-Z0-9_$\(\[\\`]",
            ),
            xss_active_frame_src: re_ascii(
                r"(?i)<\s*(?:iframe|frame|object|embed|base|script)\b[^>]{0,280}\b(?:src|href|data|srcdoc)\s*=\s*['\x22`]?\s*(?:javascript:|vbscript:|data:text/html|data:image/svg\+xml|//|http)",
            ),
            xss_active_tag_sink: re_ascii(
                r"(?i)<\s*(?:iframe|svg|use|object|embed|math|img|body|video|audio|source|details|marquee|input|button|form|meta|link|style|base|animate|set|isindex|keygen|xss|a|bgsound|applet|table|td|div|layer|ilayer|frameset)\b[^>]{0,280}(?:\bon[a-z]+\s*=|\b(?:src|href|xlink:href|formaction|action|data|srcdoc|background|poster|content|dynsrc|lowsrc)\s*=\s*['\x22`]?\s*(?:javascript:|vbscript:|data:text/html|data:image/svg\+xml|\d+\s*;\s*url=)|\btype\s*=\s*['\x22]?text/html\b|<script|expression\s*\(|animation-name\s*:|behavior\s*:\s*url\s*\()",
            ),
            xss_style_sink: re_ascii(
                r"(?i)(?:<\s*style\b[^>]*>[^<]{0,240}(?:@keyframes|@import|expression\s*\(|javascript:|behavior\s*:)|\bstyle\s*=\s*['\x22]?[^'\x22>]{0,120}(?:expression\s*\(|javascript:|behavior\s*:\s*url\s*\(|-moz-binding\s*:\s*url\s*\())",
            ),
            xss_obj_param: re_ascii(
                r"(?i)<\s*object\b[^>]*>\s*<\s*param\b[^>]*\b(?:url|movie|src|code)\b",
            ),
            xss_data_html: re_ascii(r"(?i)data\s*:\s*text/html(?:\s*;\s*base64)?\s*,"),
            xss_exec_call: re_ascii(
                r"(?i)(?:\b(?:alert|prompt|confirm)(?:\s*\.\s*(?:call|apply))?\s*(?:\(\s*(?:\d+|['\x22`]|document[\.\[]|window[\.\[]|top\.|parent\.|self\.|location\b|this\b|true\b|false\b|xss\b|origin\b|domain\b|1/1|String\.|atob\(|unescape\(|/[^/]+/|null\b|\s*,\s*['\x22`]|\))|`[^`]{0,64}`)|\b(?:window|top|parent|self|frames|this|globalThis)\s*\[\s*['\x22`]\s*(?:alert|prompt|confirm|eval|Function|setTimeout|setInterval|open|location)\s*['\x22`]\s*\]|\bdocument\.(?:cookie|domain|write\s*\(|writeln\s*\(|location\s*=)|\b(?:window|top|self|parent)\.location\s*=|\blocation\.(?:replace|assign)\s*\(\s*['\x22`]|\bString\.fromCharCode\s*\(\s*\d|\beval\s*(?:\(\s*(?:atob|unescape|decodeURI|String\.|['\x22`])|`[^`]{1,96}`)|\b(?:new\s+)?Function\s*\(\s*['\x22`][^'\x22`]{2,120}['\x22`]\s*\)\s*\(|\bReflect\.apply\s*\(\s*(?:alert|prompt|confirm|eval|Function)\b|\{\s*constructor\s*:\s*function|\+ADw-(?:script|svg|img|iframe|body)\b|['\x22`]\s*>\s*<\s*(?:script|svg|img|iframe|body|details|math|object|embed|style)\b)",
            ),
            xss_jsfuck: re_ascii(
                r"(?:\(\s*!\s*\[\s*\]\s*\+\s*\[\s*\]\s*\)|\(\s*\+\s*\{\s*\}\s*\+\s*\[\s*\]\s*\)|\[\s*\]\s*\[\s*\[\s*\]\s*\]\s*\+\s*\[\s*\]|!\+\[\]\+!!\[\]|(?:\[\s*\]\s*\+\s*!?\[\s*\]|!\+\[\]|!!\[\]|\+\{\}\+\[\]|!\[\]\+\[\]){2,})",
            ),
            xss_ssi: re_ascii(
                r"(?i)<!--\s*#(?:exec|include|echo|config|flastmod|fsize|printenv)\b",
            ),
            cmdi_chain: re_ascii(
                r"(?i)(?:(?:;|&&|\|\||\||`|\$\()\s*(?:/bin/|/usr/bin/|/sbin/)?(?:(?:whoami|uname|pwd|hostname|sh|bash|zsh|dash|ksh|nc|ncat|netcat|socat|busybox|curl|wget|python|python3|perl|ruby|php|awk|sed|nslookup|dig|chmod|chown|rm|cp|mv|touch|expr|tee|xargs|printenv|ifconfig|netstat|traceroute|tracert|crontab|sudo|nohup|telnet|openssl|base64|xxd|hexdump|grep|tar|gzip|strings|gcc|powershell|pwsh|cmd(?:\.exe)?|certutil|bitsadmin|reg(?:\.exe)?|wmic|whoami\.exe|tasklist|netsh|net\s+(?:user|localgroup|view|share)|type\s+(?:[a-z]:|%[a-z]+%)\\|icacls|schtasks|ipconfig|systeminfo)\b(?:\s|$|[;&|\)`<>]|\x22\s*[,}\]])|(?:id|ls|dir|ps|env|ver|arp|who)\b(?:\s*(?:$|[;&|\)`<>]|\x22\s*[,}\]]|-[a-zA-Z]|[/\\~%]))|(?:cat|tac|nl|od|head|tail|rev|more|less)\b(?:\s+(?:-[a-zA-Z0-9]|[/\\.~*$<]|etc/|win\.ini|boot\.ini)|\s*<\s*[/\\a-z.])|find\s+[/\\.~]|sleep\s+\d|kill\s+(?:-\d|\d)|ping\s+(?:-[ncw]\s+\d|\d{1,3}\.|[a-z0-9-]+\.[a-z]{2,})|ip\s+(?:addr|a\b|r\b|route|link)|host\s+(?:[a-z0-9-]+\.[a-z]{2,}|-[a-z])|echo\s+(?:-[en]+\s+|['\x22\$`]|[a-zA-Z0-9_/.+-]{1,32}\s*(?:$|[;&|\)`<>]|\x22\s*[,}\]])))|&\s*(?:whoami|uname|hostname|ipconfig|systeminfo|tasklist|net\s+(?:user|localgroup)|cmd(?:\.exe)?|powershell|nslookup|type\s+(?:[a-z]:|%[a-z]+%)\\|dir\s+(?:[a-z]:|%[a-z]+%)\\|ping\s+-[ncw]\s+\d)\b(?:\s|$|[;&|\)`<>]|\x22\s*[,}\]])|(?:<crlf>|%0a|%0d%0a|\\r\\n|\\n)\s*(?:/bin/|/usr/bin/|/sbin/)?(?:cat\s+[/\\.~]|id\b(?:\s*(?:$|[;&|\r\n]|\x22\s*[,}\]]))|ls\b(?:\s*(?:$|[;&|\r\n]|\x22\s*[,}\]]|-[a-zA-Z]|[/\\~]))|pwd\b(?:\s*(?:$|[;&|\r\n]|\x22\s*[,}\]]))|dir\b(?:\s*(?:$|[;&|\r\n]|\x22\s*[,}\]]|[/\\~]))|whoami|uname|hostname|sh\s+-[ci]|bash\s+-[ci]|nc\s+-|curl\s+http|wget\s+http|ping\s+-[ncw]\s+\d|nslookup\s+|printenv|ipconfig|systeminfo|sleep\s+\d)\b|(?:;|&&|\|\||\||`|\$\()\s*\{[a-z]{2,12},[^}]{1,80}\}|%comspec%|\bcmd(?:\.exe)?\s*/[ck]\b|\b(?:bash|sh|zsh|dash)\s+-c\s+['\x22]|\bwget\s+https?://[^\s]{4,120}\s+-[Oo]\b|\b(?:/bin/|/usr/bin/)(?:whoami|id|uname|cat|nc|ncat|netcat|curl|wget|bash|sh|zsh|python\d?|perl|ruby|php)\b|\b(?:python\d?|perl|ruby)\s+-[ce]\s+['\x22]|\bphp\s+-r\s+['\x22]|\bawk\s+['\x22]BEGIN\s*\{[^}]{0,80}system\s*\()",
            ),
            cmdi_wildcard_bin: re_ascii(
                r"(?:(?:;|&&|\|\||\||`|\$\()\s*/(?:bin|\?\?\?)/[a-z?*]{2,12}\b|/\?\?\?/\?\?\?/\S+)",
            ),
            cmdi_shellshock: re_ascii(r"(?:^|[\s=:])\(\s*\)\s*\{\s*[^}]{0,80}\}\s*;"),
            cmdi_os_targets: re_ascii(
                r"(?i)(?:/etc/(?:passwd|shadow|hosts|issue|group)|/proc/self/(?:environ|cmdline|fd)|/bin/(?:sh|bash|zsh)|cmd\.exe\s*/[ck]\b|powershell(?:\.exe)?\s+-(?:enc|encodedcommand|nop|w\s+hidden|c\b)|\b(?:invoke-expression|invoke-webrequest)\b|\biex\s*\(|\bnew-object\s+net\.webclient\b|\bdownloadstring\s*\(|/dev/tcp/|mkfifo\s+/tmp|\$\{ifs\}|<\?php\b|\b(?:system|passthru|shell_exec|popen|proc_open)\s*\(|\$\{@?(?:print|system|eval|assert)\s*\()",
            ),
            lfi_sensitive: re_ascii(
                r"(?i)(?:(?:/|\\)(?:etc/(?:passwd|shadow|hosts|issue|group|crontab|fstab|nginx|apache2|httpd|mysql|ssh|php|resolv\.conf|shells|profile|motd|subuid|subgid)|proc/(?:self/|version|cpuinfo|mounts|net/|sys/|interrupts)|sys/class\b|var/log/(?:apache|nginx|httpd|auth|syslog|messages)|windows/(?:win\.ini|system\.ini|system32)|winnt/(?:win\.ini|system32)|inetpub/wwwroot)|(?:^|[/?&=\s'\x22])(?:etc/(?:passwd|shadow|hosts|group)|windows/(?:win\.ini|system\.ini|system32)|winnt/(?:win\.ini|system32)|proc/self/(?:environ|cmdline)|boot\.ini)(?:\b|$)|boot\.ini|web\.config|(?:^|[/?&=\\])(?:web-inf|meta-inf)/(?:web\.xml|classes|lib|manifest\.mf)|(?:/|^)(?:\.env(?:\.[a-z0-9_-]+)?|\.htaccess|\.htpasswd|\.ds_store|\.aiignore|\.cursor/mcp\.json|\.aider/|\.zed/|\.n8n/config|\.git/(?:config|HEAD)|\.svn/entries|\.aws/credentials|\.ssh/(?:id_rsa|id_dsa|id_ed25519|authorized_keys|known_hosts)|id_rsa|id_dsa|id_ed25519|authorized_keys|bash_history|wp-config\.php(?:\.bak)?|server\.xml|application\.properties|httpd\.conf|nginx\.conf|php\.ini|my\.cnf)(?:\b|$)|[a-z]:\\(?:windows|winnt|users|program\s+files|inetpub|boot\.ini)|file:///|php://(?:filter|input|expect|memory|temp)|expect://|phar://|zip://|jar:http)",
            ),
            lfi_param_trav: re_ascii(
                r"(?i)(?:\.\./|\.\.\\|\.{2,}//|\.{2,}\\\\|\.\.\\/|%2e%2e|%252e%252e|%25252e|\.\.%2f|\.\.%5c|\.%2e/|%2e\./|\.\.;|0x5c0x2e|\.\.<bad_utf8>|\.\.%00|%c0%ae|%c0%af|%c0%2f|%c0%5c|%c1%9c|%e0%80%af|%u002e%u002e|%uff0e|%uff0f|%uff3c|%u2215|%u2216|\.\.%ef%bc%8f|\.\.%ef%bc%bc)",
            ),
            lfi_bad_utf8: re_ascii(
                r"(?i)(?:<bad_utf8>[^|]{0,120}(?:etc|passwd|shadow|win\.ini|boot\.ini|proc|windows)|\.\.<bad_utf8>|<bad_utf8>\.\.)",
            ),
            lfi_header_trav: re_ascii(r"(?i)(?:0x5c0x2e|\.\./\.\./|\.\.\\\.\.\\|\.\.;)"),
            rfi_remote_ip: re_ascii(
                r"(?i)[?&][a-z0-9_.-]{1,32}=(?:https?|ftp)://(?:\[[0-9a-f:]+\]|(?:[0-9a-f]{1,4}:){2,7}[0-9a-f]{0,4}|(?:\d{1,3}\.){3}\d{1,3})(?::\d{1,5})?/[^\s&]{1,120}\.(?:php\d?|phtml|jsp|jspx|asp|aspx|sh|pl|py|rb|txt|inc|exe)\b",
            ),
            ssti_jndi: re_ascii(
                r"(?i)(?:\$\{\s*(?:jndi|env|sys|java|lower|upper|base64|ctx|date|main|bundle|spring|k8s|::):|\$\{\s*\$\{|\{\{[^}]{0,180}(?:\d+\s*[\*\+\-/]\s*['\x22]?\d+['\x22]?|__class__|__mro__|__subclasses__|__globals__|__builtins__|__import__|cycler|lipsum|config\.items|self\._TemplateReference|popen|getRuntime|os\.system|_self\.env)|\$\{[^}]{0,140}(?:T\s*\(\s*java\.lang|Runtime\.getRuntime|\d+\s*\*\s*['\x22]?\d+['\x22]?|freemarker\.template|new\s+java\.|__import__)|%\{[^}]{0,220}(?:#context|#application|#session|#request|#_memberAccess|@java\.lang\.|com\.opensymphony\.xwork2|\d+\s*\*\s*['\x22]?\d+['\x22]?)|#\{[^}]{0,140}(?:\d+\s*\*\s*['\x22]?\d+['\x22]?|T\s*\(\s*java\.lang|Runtime|ProcessBuilder)|\*\{[^}]{0,120}(?:\d+\s*\*\s*['\x22]?\d+['\x22]?|T\s*\(\s*java\.lang|Runtime)|\{(?:system|passthru|shell_exec|self::getStreamVariable)\s*\(|#set\s*\(\s*\$[a-z_]\w*\s*=|\{%\s*(?:set|if|for|import|macro)\b[^%]{0,120}(?:__|system|popen|exec|Runtime|import|cycler|lipsum|config)|<%\s*=?\s*(?:Runtime|ProcessBuilder|os\.|eval|system|`[^`]{1,60}`|IO\.popen|File\.read|open\s*\(|\d+\s*\*\s*['\x22]?\d+['\x22]?)|<#assign\b[^>]{0,120}(?:freemarker\.template|Execute))",
            ),
            php_attack: re_ascii(
                r"(?i)(?:<\?php\b|<\?\s+(?:exec|system|passthru|shell_exec|eval|assert|include|require|phpinfo)\s*\(|<\?xml\s*:echo\b|\{php\}|\$_(?:GET|POST|REQUEST|COOKIE|SERVER|FILES)\s*\[|\b(?:phpinfo\s*\(\s*\)|pcntl_exec\s*\(|call_user_func(?:_array)?\s*\(|preg_replace\s*\([^)]{0,80}/e['\x22]|unserialize\s*\(|create_function\s*\(|(?:eval|assert)\s*\(\s*(?:base64_decode|gzinflate|gzuncompress|str_rot13|\$_(?:GET|POST|REQUEST|COOKIE)))|\bO:\d+:\x22[A-Za-z_\\]{2,64}\x22:\d+:\{|(?:#post_render|#lazy_builder|#pre_render|#access_callback)\b[^&\r\n]{0,80}\b(?:exec|system|passthru|shell_exec|assert|call_user_func)\b)",
            ),
            java_attack: re_ascii(
                r"(?i)(?:java\.lang\.(?:Runtime|ProcessBuilder|ClassLoader|System|Thread|Process)|javax\.script\.(?:ScriptEngine|ScriptEngineManager)|java\.net\.URLClassLoader|SecureGroovyScript/checkScript|@groovy\.transform\.ASTTest|\$\\+[A-Za-z]\{[^}]{0,120}(?:\d+\s*\*\s*\d+|Runtime|ProcessBuilder|class)|\bClass\.forName\s*\(|\bgetRuntime\s*\(\s*\)\s*\.\s*exec\s*\(|class\.module\.classLoader|#_memberAccess|#context\s*(?:=\s*#|\.\s*get\s*\()|@java\.lang\.|com\.opensymphony\.xwork2|com\.mchange\.v2\.c3p0|com\.sun\.rowset\.JdbcRowSetImpl|org\.apache\.commons\.collections|struts\.valueStack|ClassPathXmlApplicationContext|script::|(?:^|[^A-Za-z0-9+/])rO0AB[A-Za-z0-9+/=]{8,})",
            ),
            node_rsc: re_ascii(
                r"(?i)(?:__proto__|_\$\$ND_FUNC\$\$_|constructor\s*(?:\.|\[['\x22])prototype\b|constructor\.constructor\s*\(|process\.mainModule|require\s*\(\s*['\x22]child_process['\x22]\s*\)|\bglobal\.process\b|\b__js_function\b|\x22resolved_model\x22[^}]{0,200}\x22_prefix\x22|!!python/object(?:/apply|/new)?|tag:yaml\.org,2002:python/|__import__\s*\(\s*['\x22]os['\x22]\s*\)|subprocess\.(?:Popen|call|check_output|run)\s*\(|\bos\.(?:system|popen)\s*\()",
            ),
            xxe_re: re_ascii(
                r"(?i)(?:<!entity\b[^>]{0,512}(?:system|public)\s+['\x22]|<!entity\s+%?\s*[a-z_][\w.-]*\s+['\x22]|<!doctype\b[^>]{0,512}(?:\[\s*<!(?:entity|element|attlist|notation)\b|\b(?:system|public)\s+['\x22])|<!doctype\s+[a-z_][\w.-]*\s*\[|<!element\s+[a-z_][\w.-]*\s+(?:any|\()|<!attlist\s+[a-z_][\w.-]*\s+|<!notation\s+[a-z_][\w.-]*\s+|<\s*xi:include\b[^>]{0,160}\bhref\s*=|\bxmlns:xi\s*=\s*['\x22]http://www\.w3\.org/2001/xinclude['\x22]|\bxmlns:xsl\s*=\s*['\x22]http://www\.w3\.org/1999/xsl/transform['\x22]|\bxsi:(?:noNamespace)?schemaLocation\s*=\s*['\x22]https?://|<\s*xsl:(?:stylesheet|transform|value-of|import|include|script)\b|\b(?:unparsed-text|fn:doc)\s*\(|\bsystem\s+['\x22](?:file|php|expect|gopher)://|document\s*\(\s*['\x22]file:)",
            ),
            nosql_re: re_ascii(
                r"(?i)(?:(?:[\x22'\{\s,])\$(?:ne|gt|gte|lt|lte|regex|where|nin|exists|elemMatch|lookup|accumulator|jsonSchema|expr|function|nor)[\x22']?\s*:|(?:[\x22'\{\s,])\$(?:in|eq|or|and|not)[\x22']?\s*:\s*(?:\[|\{|['\x22]|\d|null|true|false)|\[\$(?:ne|gt|gte|lt|lte|regex|where|nin|in|eq|exists|not|or|and)\]|(?:\$where\s*[:=]\s*['\x22]?\s*(?:function|this\.|sleep|\d+\s*[!=]=\s*\d+|['\x22]\w['\x22]\s*[!=]=))|['\x22]\s*(?:\|\||&&)\s*(?:['\x22]?\d{1,6}['\x22]?\s*[!=]=\s*['\x22]?\d{1,6}['\x22]?|['\x22][a-z0-9]{0,4}['\x22]\s*[!=]=\s*['\x22][a-z0-9]{0,4}['\x22]|true\b|!0\b|this\.[a-z_]\w*)|(?:['\x22]|\b\d)\s*;\s*(?:return\s*(?:\(\s*)?(?:true|1|['\x22]['\x22]\s*==)|var\s+\w+\s*=|while\s*\(\s*(?:1|true)\s*\)|sleep\s*\(\s*\d+\s*\))|\b(?:this\.(?:password|passwd|username|admin|secret|token)\b|this\.[a-z_]\w*\.match\s*\(|db\.[a-z_]\w*\.(?:find|insert|remove|drop|eval)\s*\(|new\s+date\s*\(\s*\)\s*;[^;]{0,60}while\s*\())",
            ),
            ldap_re: re_ascii(
                r"(?i)(?:\)\s*\(\s*(?:\||&|!|\*|(?:uid|cn|sn|mail|objectclass|userpassword|memberof|sAMAccountName|givenName|description)\s*=)|\)\s*\(\s*\(\s*(?:\||&|!)|\*\s*\)\s*\(\s*(?:\||&|!)|\)\s*\(\s*(?:&|\|)\s*\)|\*\s*\(\s*(?:\||&)\s*\([a-z0-9_.-]{1,32}\s*=|\(\s*(?:\||&|!)\s*\(\s*(?:uid|cn|sn|mail|objectclass|userpassword|password|member|sAMAccountName)\s*=|\(\s*(?:\||&|!)\s*\(\s*[a-z0-9_.-]{1,32}\s*=\s*\*|\(\s*(?:uid|cn|objectclass)\s*=\s*\*?\s*<nul>|\*\s*\)\s*(?:<nul>|%00)|\*\s*\)\s*\(\s*[a-z0-9_]+\s*=\*|\]\s*\|\s*//[a-z*]|count\s*\(\s*//\*|'\s*\]\s*or\s*'\s*1\s*'\s*=\s*'1|\b(?:string-length|substring)\s*\(\s*//|'\s*or\s+count\s*\(\s*/|//\*\[contains\s*\()",
            ),
            url_in_val: Regex::new(
                r"(?i)\b(https?|gopher|dict|ftp|ldap|tftp)://([^/\s\x22'&<>@]+@)?(\[[0-9a-fA-F:.]+\]|[^/\s:\x22'&<>?#]+)",
            )
            .unwrap(),
            ssrf_meta_host: re_ascii(
                r"(?i)\b(?:169\.254\.169\.254|169\.254\.170\.2|metadata\.google\.internal|100\.100\.100\.200|fd00:ec2::254)\b",
            ),
            analytics_url_keys: re_ascii(
                r"(?i)(?:accessurl|referrer|referer|page_url|pageurl|dl|dr|originurl|fromurl|sourceurl|landing_page)\s*=\s*$",
            ),
            crlf_split: re_ascii(
                r"(?i)(?:(?:<crlf>|%0d%0a|%0a|%0d|%c4%8a|%c4%8d|%c0%8a|%c0%8d|%e5%98%8a|%e5%98%8d)\s*(?:set-cookie:|location:|content-type:|content-length:|content-disposition:|content-security-policy:|transfer-encoding:|http/[12]\.[01]|host:|expires:|pragma:|server:|x-[a-z0-9_-]{2,32}:|cache-control:|access-control-allow-origin:|strict-transport-security:|refresh:|<script|<html|<svg|<img|<body|bcc:|cc:|to:|from:|subject:|mime-version:)|%e2%80%a8|%c2%85|%e5%98%8[ad]|%c0%8[ad])",
            ),
            mail_inj: re_ascii(
                r"(?i)(?:(?:<crlf>|%0d%0a|%0a|%0d|\\r\\n|\\r|\\n|\\u000[ad]|\\x0[ad]|\r\n|\r|\n)\s*(?:(?:bcc|cc|mime-version|reply-to|return-path|content-transfer-encoding|x-mailer)\s*(?::|%3a)|(?:to|from)\s*(?::|%3a)\s*[^\r\n]{0,64}@[a-z0-9.-]+|(?:helo|ehlo|vrfy|expn)\s+[a-z0-9._@-]+)|(?:<crlf>|%0d%0a|%0a|%0d|\\r\\n|\\n|\\u000[ad]|\\x0[ad])\s*subject\s*(?::|%3a)|(?:^|[=&\x22'\s,;])(?:bcc|cc|reply-to|return-path|mime-version|content-transfer-encoding)\s*(?::|%3a)\s*[^\s&\x22'<>]{1,64}@[a-z0-9.-]+|\b(?:mail\s+from|rcpt\s+to)\s*:\s*(?:<|[^\s\r\n]{1,64}@[a-z0-9.-]+)|-OQueueDirectory=|\bsendmail\s+-t\b|\$\{run\{|content-type\s*:\s*multipart/mixed\s*;)",
            ),
            open_redirect: re_ascii(
                r"(?i)(?:^|[?&])(?:redirect(?:_uri|_url|_to)?|next|return(?:_url|_to|url)?|dest(?:ination)?|redir|goto|continue|target|forward|out|url|callback)\s*=\s*(?:///+[a-z0-9.-]+\.[a-z]{2,}|/\\[a-z0-9.-]+|\\/[a-z0-9.-]+|https?://[^/\s&@]{1,64}@[a-z0-9.-]+\.[a-z]{2,})",
            ),
            scanner_ua: re_ascii(
                r"(?i)(?:^(?:UserA|user-a)gent$|Moz(?:illa/(?:6\.0|5\.(?:g|0 \(compatible; (?:Panoptic|AppScan;))|4\.0 \(Hydra\))|lila)|\b(?:sqlmap|nikto|nmap|masscan|zgrab|dirbuster|gobuster|wpscan|nuclei|acunetix|appspider|burpsuite|burp\s+collaborator|hydra|commix|havij|nessus|openvas|metasploit|xsstrike|ffuf|fuzz\s+faster|feroxbuster|dalfox|jaeles|w3af|arachni|appscan|netsparker|nettacker|netlab360|skipfish|webinspect|morfeus|zmeu|paros|pangolin|jsql|sqlninja|bbqsql|absinthe|bsqlbf|fimap|lfi\s*suite|lfimap|tplmap|sstimap|nosqlmap|ssrfmap|gopherus|dotdotpwn|wfuzz|patator|medusa|brutus|whatweb|whatwaf|wprecon|wpprobe|joomscan|droopescan|cmsmap|ratproxy|vega/|grabber|blackwidow|n-stealth|n-stalker|noseyparker|qualys|qualysguard|grendel-scan|dirb/|zaproxy|owasp\s+zap|wapiti|webscarab|invicti|ironwasp|libwhisker|xsser|sqlpowerinjector|dirsearch|rustscan|tenable|rapid7|nexpose|insightvm|interactsh|oastify|shodan|censys|webshag|cgichk|sqlsus|jbrofuzz|subfinder|httprint|httrack|webcopier|webstripper|emailcollector|emailextractor|fhscan|drupwn|foospidy|inspath|nsauditor|pmafind|toata|webbandit|libwww-perl|lwp-trivial|webzip|teleport\s+pro|larbin|betabot|bewica-security-scan|bfac|detectify|graphw00f|graphql-cop|hexometer|jorgee|l9explore|l9tcpid|kadimus|php2shell|securityagent|sitelockspider|sysscan|shortscan|tsunamisecurityscanner|trufflehog|tinja|ghauri|yeswehack-hunter)\b)",
            ),
            graphql_introspect: re_ascii(
                r"(?i)(?:\b__schema\b|\b__type\s*\(|(?:\{\s*\x22query\x22\s*:[^\}]{1,200}\}\s*,\s*){2,}\{\s*\x22query\x22\s*:|(?:@(?:skip|include|defer)\b[^@]{0,24}){4,})",
            ),
            graphql_alias: Regex::new(r"\b[a-zA-Z_]\w*\s*:\s*[a-zA-Z_]\w*\s*\(").unwrap(),
            smuggling_re: re_ascii(
                r"(?i)(?:content-length\s*:.*?(?:transfer-encoding|x-original-transfer-encoding)\s*:|(?:transfer-encoding|x-original-transfer-encoding)\s*:.*?content-length\s*:)",
            ),
            path_extract: Regex::new(r"\bpath=([^\s|]+)").unwrap(),
            sqli_subquery_taut: re_ascii(
                r"(?i)(?:['\x22`\)]\s*(?:or|and|xor|\|\||&&)\s*(?:\(\s*|not\s+)*(?:\d+\s*(?:=|!=|<>|<|>)\s*(?:\d+|\(\s*select\b)|['\x22`]\w*['\x22`]\s*(?:=|!=|<>|\blike\b)\s*['\x22`]?\w*['\x22`]?|['\x22`]\s*=\s*['\x22`]|true\b)|['\x22`]\s*;\s*(?:select|drop|exec|waitfor|declare|insert|update|delete)\b|(?:['\x22`]\s*#(?:\s|$|&)|(?:or|and)\s+\d+\s*=\s*\d+\s*#)|\b\d{1,6}\s+(?:or|and)\s+\d{1,6}\s*=\s*\d{1,6}(?:\s*(?:&|$|--|#|/\*|;)))",
            ),
            sqli_extra_func: re_ascii(
                r"(?i)(?:\b(?:dbms_lock\.sleep|dbms_pipe\.receive_message|utl_http\.request|utl_inaddr\.get_host_address)\s*\(|\b(?:from|join)\s+(?:mysql\.user|pg_catalog\.pg_tables|sqlite_master)\b|\b(?:xp_dirtree|master\.\.xp_\w+)\b|\b(?:database|user|current_user|system_user|schema)\s*\(\s*\)\s*(?:,|\)|--|\#|/\*|;|'|\x22)|@@(?:hostname|basedir|global\.version)\b|\bchr\s*\(\s*\d{2,3}\s*,|\bcase\s+when\s+(?:\d+\s*=\s*\d+|\([^)]{1,40}\))\s+then\b|\bif\s*\(\s*\d+\s*=\s*\d+\s*,\s*(?:sleep|benchmark|pg_sleep)\s*\()",
            ),
            sqli_extra_stacked: re_ascii(
                r"(?i)(?:\bdeclare\s+@[a-z_]\w*\s+(?:n?var)?char\s*\(|\bexec(?:ute)?\s*\(\s*['\x22][^'\x22]{0,80}(?:xp_|sp_|master\.\.|select\s|cmdshell))",
            ),
            sqli_referer_search: Regex::new(
                r"(?i)(?:Referer:/search\?[^;]{0,2000}|\x22?(?:referer|referrer|loc|url|dl|dr|u|r)\x22?\s*[:=]\s*\x22?https?://[^\x22&\s]{1,120}/search/?\?(?:q|searchQuery)=[^\x22&\n]{1,2000}|(?:^|[?&\s])(?:q|searchQuery)=site:[a-z0-9.-]+\s+[^&\n]{1,2000}|path=/search/?\s+query=(?:q|searchQuery)=[^&\n]{1,2000})",
            )
            .unwrap(),
        }
    }

    fn check_js_uri(&self, s: &str) -> bool {
        // Per WHATWG URL spec, browsers strip ASCII tab/CR/LF inside scheme names (`java\tscript:`)
        let low = if s.contains('\t') || s.contains('\r') || s.contains('\n') {
            s.replace(['\t', '\r', '\n'], "").to_ascii_lowercase()
        } else {
            s.to_ascii_lowercase()
        };
        for needle in ["javascript:", "vbscript:"] {
            let mut off = 0usize;
            while let Some(pos) = low[off..].find(needle) {
                let abs = off + pos + needle.len();
                let mut rest = low[abs..].trim_start();
                // Skip leading JS single-line or block comments
                if rest.starts_with("//") {
                    if let Some(nl) = rest.find('\n') {
                        rest = rest[nl + 1..].trim_start();
                    }
                } else if rest.starts_with("/*") {
                    if let Some(end) = rest.find("*/") {
                        rest = rest[end + 2..].trim_start();
                    }
                }
                // Exclude benign no-op `javascript:void(0)` / `javascript:void()`
                let is_noop_void = if let Some(after_v) = rest.strip_prefix("void") {
                    let av = after_v.trim_start();
                    if let Some(inside) = av.strip_prefix('(') {
                        let ins = inside.trim_start();
                        ins.starts_with(')') || ins.starts_with("0)") || ins.starts_with("0 )")
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !is_noop_void && !rest.is_empty() {
                    let starts_exec = rest.starts_with("window.")
                        || rest.starts_with("document.")
                        || rest.starts_with("location.")
                        || rest.starts_with("top.")
                        || rest.starts_with("parent.")
                        || rest.starts_with("self.")
                        || rest.starts_with("this.")
                        || rest.starts_with("new ")
                        || rest.starts_with("throw ")
                        || rest.starts_with("import(")
                        || rest.starts_with('`')
                        || rest.starts_with('\'')
                        || rest.starts_with('"')
                        || rest.starts_with("void(")
                        || {
                            // identifier followed by `(`
                            let b0 = rest.as_bytes()[0];
                            if b0.is_ascii_alphabetic() || b0 == b'_' || b0 == b'$' {
                                let id_end = rest
                                    .bytes()
                                    .take_while(|b| {
                                        b.is_ascii_alphanumeric() || matches!(b, b'_' | b'$' | b'.')
                                    })
                                    .count();
                                let tail = rest[id_end..].trim_start();
                                tail.starts_with('(') || tail.starts_with('`')
                            } else {
                                false
                            }
                        };
                    if starts_exec {
                        return true;
                    }
                }
                off = abs;
            }
        }
        false
    }

    pub fn check_xss(&self, text: &str) -> Option<&'static str> {
        let needs_deobf = text.contains('\\')
            || text.contains("&#")
            || text.contains("&lt;")
            || text.contains("&gt;")
            || text.contains("&LT;")
            || text.contains("&bsol;")
            || text.contains("&BSOL;")
            || text.contains("%u")
            || text.contains("%U")
            || (text.len() <= 16_384
                && text.contains('+')
                && (text.contains('\'') || text.contains('"')));
        let owned;
        let s: &str = if needs_deobf {
            owned = deobfuscate_js(text);
            &owned
        } else {
            text
        };
        let sb = s.as_bytes();
        let has_lt = s.contains('<');
        if has_lt {
            if self.xss_script_tag.is_match(sb) {
                return Some("xss:script_tag");
            }
            if s.contains('=') && self.xss_tag_event.is_match(sb) {
                return Some("xss:event_handler");
            }
            if self.xss_active_frame_src.is_match(sb)
                || self.xss_active_tag_sink.is_match(sb)
                || self.xss_style_sink.is_match(sb)
                || self.xss_obj_param.is_match(sb)
            {
                return Some("xss:active_tag_sink");
            }
            if s.contains("<!--") && self.xss_ssi.is_match(sb) {
                return Some("xss:ssi_directive");
            }
        }
        if s.contains('=') && self.xss_event_handler.is_match(sb) {
            return Some("xss:event_handler");
        }
        if s.contains(':') && self.check_js_uri(s) {
            return Some("xss:js_uri_exec");
        }
        if s.contains(':') && self.xss_data_html.is_match(sb) {
            return Some("xss:data_uri_html");
        }
        if s.contains('=') && self.xss_style_sink.is_match(sb) {
            return Some("xss:active_tag_sink");
        }
        if (s.contains('(')
            || s.contains('`')
            || s.contains('[')
            || s.contains('.')
            || s.contains('{')
            || s.contains("+ADw-")
            || has_lt)
            && self.xss_exec_call.is_match(sb)
        {
            return Some("xss:js_exec_sink");
        }
        if s.contains("[]") && self.xss_jsfuck.is_match(sb) {
            return Some("xss:jsfuck_obfuscation");
        }
        None
    }

    fn extract_non_ref_headers(text: &str) -> Option<String> {
        let (_, hdr) = text.split_once(" hdr=")?;
        let mut out = String::new();
        for seg in hdr.split(" ; ") {
            let s = seg.trim();
            if let Some((hk, hv)) = s.split_once(':') {
                let hkl = hk.trim().to_ascii_lowercase();
                if !matches!(
                    hkl.as_str(),
                    "referer"
                        | "origin"
                        | "host"
                        | "content-type"
                        | "authorization"
                        | "proxy-authorization"
                ) {
                    if !out.is_empty() {
                        out.push(' ');
                    }
                    out.push_str(hv.trim());
                }
            }
        }
        if out.is_empty() { None } else { Some(out) }
    }

    pub fn check_cmdi(&self, text: &str) -> Option<&'static str> {
        if self.cmdi_shellshock.is_match(text.as_bytes()) {
            return Some("cmdi:shellshock");
        }
        let no_hdr = text.split(" hdr=").next().unwrap_or(text);
        let extra_hdr = Self::extract_non_ref_headers(text);
        let owned_zone;
        let payload_zone: &str = match extra_hdr {
            Some(ref eh) => {
                owned_zone = format!("{} {}", no_hdr, eh);
                &owned_zone
            }
            None => no_hdr,
        };
        let needs_ifs = payload_zone.contains("$IFS")
            || payload_zone.contains("${IFS}")
            || payload_zone.contains("${ifs}");
        let needs_q = payload_zone.contains("''")
            || payload_zone.contains("\"\"")
            || payload_zone.contains("$@")
            || payload_zone.contains("$*");
        let norm_owned;
        let norm: &str = if needs_ifs || needs_q {
            let mut s = payload_zone
                .replace("${IFS}", " ")
                .replace("${ifs}", " ")
                .replace("$IFS", " ");
            if needs_q {
                for _ in 0..3 {
                    let next = s
                        .replace("''", "")
                        .replace("\"\"", "")
                        .replace("$@", "")
                        .replace("$*", "");
                    if next == s {
                        break;
                    }
                    s = next;
                }
            }
            norm_owned = s;
            &norm_owned
        } else {
            payload_zone
        };
        let nb = norm.as_bytes();
        if self.cmdi_chain.is_match(nb) || self.cmdi_wildcard_bin.is_match(nb) {
            return Some("cmdi:shell_chain");
        }
        if self.cmdi_os_targets.is_match(text.as_bytes())
            || (norm.len() != text.len() && self.cmdi_os_targets.is_match(nb))
        {
            return Some("cmdi:os_sink_or_php");
        }
        None
    }

    pub fn check_lfi_rfi(&self, text: &str) -> Option<&'static str> {
        let url_zone = text
            .split(" body=")
            .next()
            .unwrap_or(text)
            .split(" hdr=")
            .next()
            .unwrap_or(text);
        if self.lfi_sensitive.is_match(text.as_bytes()) {
            return Some("lfi:sensitive_file_or_wrapper");
        }
        if self.lfi_bad_utf8.is_match(url_zone.as_bytes()) {
            return Some("lfi:overlong_utf8_traversal");
        }
        if self.rfi_remote_ip.is_match(url_zone.as_bytes()) {
            return Some("rfi:remote_ip_include");
        }
        if let Some(caps) = self.path_extract.captures(text) {
            let p = &caps[1];
            let pl = p.to_ascii_lowercase();
            if p.contains("..;") {
                return Some("lfi:path_param_traversal");
            }
            if p.contains("../")
                || p.contains("..\\")
                || p.ends_with("/..")
                || p.contains("..<bad_utf8>")
                || pl.contains("%2e%2e")
                || pl.contains("%25252e")
                || pl.contains("%c0%ae")
                || pl.contains("%c0%af")
                || pl.contains("%c0%2f")
                || pl.contains("%c0%5c")
                || pl.contains("%c1%9c")
                || pl.contains("%e0%80%af")
                || pl.contains("%u002e%u002e")
                || pl.contains("%uff0e")
                || pl.contains("%u2215")
                || pl.contains("%u2216")
                || pl.contains("..%ef%bc%8f")
            {
                return Some("lfi:path_traversal");
            }
            if p.contains("..") {
                let mut depth = 0i32;
                let mut stack: Vec<&str> = Vec::new();
                for seg in p.split(['/', '\\']) {
                    if seg.is_empty() || seg == "." {
                        continue;
                    }
                    if seg == ".." || seg.starts_with("..;") {
                        depth -= 1;
                        if depth < 0 {
                            return Some("lfi:root_escape_traversal");
                        }
                        stack.pop();
                    } else {
                        depth += 1;
                        stack.push(seg);
                    }
                }
                let norm = format!("/{}", stack.join("/"));
                if self.lfi_sensitive.is_match(norm.as_bytes()) {
                    return Some("lfi:normalized_sensitive_target");
                }
            }
        }
        let no_hdr = text.split(" hdr=").next().unwrap_or(text);
        let non_path = self.path_extract.replace(no_hdr, "");
        if self.lfi_param_trav.is_match(non_path.as_bytes()) {
            return Some("lfi:param_traversal");
        }
        if let Some(ref extra_hdr) = Self::extract_non_ref_headers(text) {
            if self.lfi_param_trav.is_match(extra_hdr.as_bytes()) {
                return Some("lfi:header_traversal");
            }
        }
        if let Some((_, hdr_part)) = text.split_once("hdr=") {
            if self.lfi_header_trav.is_match(hdr_part.as_bytes()) {
                return Some("lfi:header_traversal");
            }
        }
        None
    }

    pub fn check_ssrf(&self, text: &str) -> Option<&'static str> {
        let no_hdr = text.split(" hdr=").next().unwrap_or(text);
        let extra_hdr = Self::extract_non_ref_headers(text);
        let payload_zone_owned;
        let payload_zone: &str = match extra_hdr {
            Some(ref eh) => {
                payload_zone_owned = format!("{} {}", no_hdr, eh);
                &payload_zone_owned
            }
            None => no_hdr,
        };
        if self.ssrf_meta_host.is_match(payload_zone.as_bytes()) {
            return Some("ssrf:metadata_host");
        }
        for caps in self.url_in_val.captures_iter(payload_zone) {
            let scheme = caps[1].to_ascii_lowercase();
            let host = &caps[3];
            if matches!(scheme.as_str(), "gopher" | "dict" | "tftp" | "ldap") {
                return Some("ssrf:dangerous_scheme");
            }
            if host_is_internal_ssrf(host) {
                let m = caps.get(0).unwrap();
                let b_start = floor_char_boundary(payload_zone, m.start().saturating_sub(28));
                let before = &payload_zone[b_start..m.start()];
                let hlow = host.to_ascii_lowercase();
                if matches!(hlow.as_str(), "localhost" | "127.0.0.1")
                    && self.analytics_url_keys.is_match(before.as_bytes())
                {
                    continue;
                }
                return Some("ssrf:internal_or_obfuscated_ip");
            }
        }
        None
    }

    pub fn scan_non_sql_vectors(
        &self,
        text: &str,
        raw_text: &str,
        flags: &mut [f32; 8],
    ) -> Vec<String> {
        let mut hits: Vec<String> = Vec::new();
        let tb = text.as_bytes();
        if let Some(h) = self.check_xss(text) {
            flags[1] = 1.0;
            hits.push(h.to_string());
        }
        if let Some(h) = self.check_cmdi(text) {
            flags[2] = 1.0;
            hits.push(h.to_string());
        }
        if let Some(h) = self.check_lfi_rfi(text) {
            flags[3] = 1.0;
            hits.push(h.to_string());
        }
        if (text.contains('{') || text.contains('<') || text.contains("#set"))
            && self.ssti_jndi.is_match(tb)
        {
            flags[4] = 1.0;
            hits.push("ssti_jndi:template_or_lookup".to_string());
        }
        if (text.contains("<?")
            || text.contains('{')
            || text.contains("$_")
            || text.contains('(')
            || text.contains(':')
            || text.contains('#'))
            && self.php_attack.is_match(tb)
        {
            flags[2] = 1.0;
            hits.push("php:code_or_deser".to_string());
        }
        if (text.contains('.')
            || text.contains('#')
            || text.contains('@')
            || text.contains('$')
            || text.contains(':')
            || text.contains("rO0AB"))
            && self.java_attack.is_match(tb)
        {
            flags[4] = 1.0;
            hits.push("java:rce_or_deser".to_string());
        }
        if (text.contains('_')
            || text.contains("prototype")
            || text.contains("constructor")
            || text.contains("process")
            || text.contains("require")
            || text.contains("python")
            || text.contains("subprocess")
            || text.contains("os."))
            && self.node_rsc.is_match(tb)
        {
            flags[4] = 1.0;
            hits.push("node_rsc:proto_or_rce".to_string());
        }
        if (text.contains('<')
            || text.contains("file:")
            || text.contains("xmlns:")
            || text.contains("schemaLocation")
            || text.contains("unparsed-text")
            || text.contains("fn:doc")
            || text.contains("SYSTEM")
            || text.contains("system"))
            && self.xxe_re.is_match(tb)
        {
            flags[4] = 1.0;
            hits.push("xxe:external_entity".to_string());
        }
        if (text.contains('$')
            || text.contains("==")
            || text.contains("!=")
            || text.contains("||")
            || text.contains("&&")
            || text.contains(';')
            || text.contains("db.")
            || text.contains("this.")
            || text.contains("Date("))
            && self.nosql_re.is_match(tb)
        {
            flags[6] = 1.0;
            hits.push("nosql:operator_injection".to_string());
        }
        if (text.contains('(') || text.contains(')') || text.contains("//"))
            && self.ldap_re.is_match(tb)
        {
            flags[6] = 1.0;
            hits.push("ldap:filter_injection".to_string());
        }
        if let Some(h) = self.check_ssrf(text) {
            flags[5] = 1.0;
            hits.push(h.to_string());
        }
        let no_hdr = text.split(" hdr=").next().unwrap_or(text);
        let raw_body_mail = if !raw_text.is_empty() {
            raw_text
                .split_once("\r\n\r\n")
                .or_else(|| raw_text.split_once("\n\n"))
                .map(|x| truncate_utf8(x.1, 4096))
                .unwrap_or("")
        } else {
            ""
        };
        let extra_hdr_mail = Self::extract_non_ref_headers(text);
        let raw_head_crlf = if !raw_text.is_empty() {
            truncate_utf8(raw_text, 4096)
        } else {
            ""
        };
        let has_crlf_cue =
            text.contains("<crlf>") || text.contains('%') || raw_head_crlf.contains('%');
        let has_mail_cue = no_hdr.contains(':')
            || no_hdr.contains("%3a")
            || no_hdr.contains("%3A")
            || no_hdr.contains("QueueDirectory")
            || no_hdr.contains("sendmail")
            || no_hdr.contains("${run{")
            || raw_body_mail.contains(':')
            || raw_body_mail.contains("%3a")
            || raw_body_mail.contains("%3A")
            || raw_body_mail.contains("QueueDirectory")
            || raw_body_mail.contains("sendmail")
            || raw_body_mail.contains("${run{")
            || extra_hdr_mail
                .as_deref()
                .map(|eh| {
                    eh.contains(':')
                        || eh.contains("%3a")
                        || eh.contains("%3A")
                        || eh.contains("QueueDirectory")
                        || eh.contains("sendmail")
                        || eh.contains("${run{")
                })
                .unwrap_or(false);
        if (has_crlf_cue
            && (self.crlf_split.is_match(tb)
                || (!raw_head_crlf.is_empty()
                    && self.crlf_split.is_match(raw_head_crlf.as_bytes()))))
            || (has_mail_cue
                && (self.mail_inj.is_match(no_hdr.as_bytes())
                    || (!raw_body_mail.is_empty()
                        && self.mail_inj.is_match(raw_body_mail.as_bytes()))
                    || extra_hdr_mail
                        .as_deref()
                        .map(|eh| self.mail_inj.is_match(eh.as_bytes()))
                        .unwrap_or(false)))
        {
            flags[7] = 1.0;
            hits.push("crlf_mail:header_injection".to_string());
        }
        if self.open_redirect.is_match(no_hdr.as_bytes()) {
            flags[6] = 1.0;
            hits.push("protocol:open_redirect".to_string());
        }
        // OWASP CRS 913100: Automated security scanner / exploit-tool User-Agent detection (strictly User-Agent header ONLY!)
        let mut ua_scanner_hit = false;
        if let Some((_, hdr_blk)) = text.split_once(" hdr=") {
            for seg in hdr_blk.split(" ; ") {
                if let Some((hk, hv)) = seg.trim().split_once(':') {
                    if hk.trim().eq_ignore_ascii_case("user-agent")
                        && self.scanner_ua.is_match(hv.trim().as_bytes())
                    {
                        ua_scanner_hit = true;
                        break;
                    }
                }
            }
        }
        if !ua_scanner_hit && !raw_text.is_empty() {
            let hdr_blk_raw = raw_text
                .split("\r\n\r\n")
                .next()
                .unwrap_or(raw_text)
                .split("\n\n")
                .next()
                .unwrap_or(raw_text);
            for ln in hdr_blk_raw.lines().skip(1) {
                if let Some((hk, hv)) = ln.split_once(':') {
                    if hk.trim().eq_ignore_ascii_case("user-agent")
                        && self.scanner_ua.is_match(hv.trim().as_bytes())
                    {
                        ua_scanner_hit = true;
                        break;
                    }
                }
            }
        }
        if ua_scanner_hit {
            flags[6] = 1.0;
            hits.push("scanner:exploit_user_agent".to_string());
        }
        if self.graphql_introspect.is_match(tb)
            || (text.to_ascii_lowercase().contains("graphql")
                && self.graphql_alias.find_iter(text).count() >= 3)
        {
            flags[6] = 1.0;
            hits.push("graphql:introspection_or_batching".to_string());
        }
        let hdr_src = if !raw_text.is_empty() {
            raw_text
                .split("\r\n\r\n")
                .next()
                .unwrap_or(raw_text)
                .split("\n\n")
                .next()
                .unwrap_or(raw_text)
        } else {
            text
        };
        let hdr_flat = hdr_src.replace("\r\n", " ").replace('\n', " ");
        let dup_cl = hdr_src
            .lines()
            .skip(1)
            .filter(|ln| {
                ln.split_once(':')
                    .map(|(k, _)| k.trim().eq_ignore_ascii_case("content-length"))
                    .unwrap_or(false)
            })
            .count()
            > 1;
        if dup_cl || self.smuggling_re.is_match(hdr_flat.as_bytes()) {
            flags[6] = 1.0;
            hits.push("protocol:http_request_smuggling".to_string());
        }
        hits
    }

    pub fn strip_benign_search_referrers_for_sqli(&self, text: &str) -> String {
        let t_low = text.to_ascii_lowercase();
        if !t_low.contains("search?q=")
            && !t_low.contains("search/?")
            && !t_low.contains("searchquery=")
            && !t_low.contains("q=site:")
        {
            return text.to_string();
        }
        self.sqli_referer_search
            .replace_all(text, |caps: &regex::Captures| {
                let full_seg = caps.get(0).unwrap().as_str();
                let (seg, trailing) =
                    if let Some(pos) = full_seg.find(" body=").or_else(|| full_seg.find(" hdr=")) {
                        (&full_seg[..pos], &full_seg[pos..])
                    } else {
                        (full_seg, "")
                    };
                let q_part = seg
                    .split_once("?q=")
                    .or_else(|| seg.split_once("searchQuery="))
                    .or_else(|| seg.split_once("query=q="))
                    .or_else(|| seg.split_once("q=site:"))
                    .map(|x| x.1)
                    .unwrap_or(seg);
                let q_low = q_part.to_ascii_lowercase();
                let has_sqli_danger = q_part
                    .bytes()
                    .any(|b| matches!(b, b'\'' | b'"' | b'`' | b';' | b'#'))
                    || q_part.contains("/*")
                    || q_part.contains("--")
                    || q_low.contains("union select")
                    || q_low.contains("union all select")
                    || q_low.contains("sleep(")
                    || q_low.contains("pg_sleep(")
                    || q_low.contains("benchmark(")
                    || q_low.contains("waitfor ")
                    || q_low.contains("extractvalue(");
                if has_sqli_danger {
                    return full_seg.to_string();
                }
                let has_non_ascii = q_part.chars().any(|c| (c as u32) > 127)
                    || q_part.contains("%E")
                    || q_part.contains("%e");
                if has_non_ascii
                    || q_low.contains("site:")
                    || seg.to_ascii_lowercase().contains("q=site:")
                    || q_part.split_whitespace().count() >= 4
                {
                    format!("Referer:/search?q=<search_query>{}", trailing)
                } else {
                    full_seg.to_string()
                }
            })
            .into_owned()
    }

    pub fn check_sqli_full(&self, sql_guard: &SqlGuard, text: &str) -> Option<&'static str> {
        let cleaned = self.strip_benign_search_referrers_for_sqli(text);
        let mut unescaped = if cleaned.contains("\\\"") {
            cleaned.replace("\\\"", "\"")
        } else {
            cleaned
        };
        if unescaped.contains("%u") || unescaped.contains("%U") {
            unescaped = decode_iis_percent_u(&unescaped);
        }
        if unescaped.contains('+') && unescaped.contains("query=") {
            if let Some(q_pos) = unescaped.find("query=") {
                let q_start = q_pos + 6;
                let rest = &unescaped[q_start..];
                let q_end = rest
                    .find(" body=")
                    .or_else(|| rest.find(" hdr="))
                    .map(|o| q_start + o)
                    .unwrap_or(unescaped.len());
                let q_rep = unescaped[q_start..q_end].replace('+', " ");
                unescaped.replace_range(q_start..q_end, &q_rep);
            }
        }
        if unescaped.contains('+')
            && unescaped.contains("body=")
            && !unescaped.contains("body={")
            && !unescaped.contains("body=[")
        {
            if let Some(b_pos) = unescaped.find("body=") {
                let b_start = b_pos + 5;
                let rest = &unescaped[b_start..];
                let b_end = rest
                    .find(" hdr=")
                    .map(|o| b_start + o)
                    .unwrap_or(unescaped.len());
                if unescaped[b_start..b_end].contains('=') {
                    let b_rep = unescaped[b_start..b_end].replace('+', " ");
                    unescaped.replace_range(b_start..b_end, &b_rep);
                }
            }
        }
        let ub = unescaped.as_bytes();
        if let Some(tag) = sql_guard.check_sqli_syntax(&unescaped) {
            return Some(tag);
        }
        if self.sqli_extra_stacked.is_match(ub) {
            return Some("sqli:stacked_query");
        }
        if self.sqli_extra_func.is_match(ub) {
            return Some("sqli:blind_or_meta_func");
        }
        if self.sqli_subquery_taut.is_match(ub) {
            return Some("sqli:boolean_tautology");
        }
        None
    }

    /// Full streaming HTTP syntax verification (canonical + up to 128 KB text body + 2-pass Base64 safe-peek).
    pub fn verify_http_full(
        &self,
        sql_guard: &SqlGuard,
        raw: &str,
        canon: &str,
        surface: &str,
        route_expected_prose: bool,
    ) -> ([f32; 8], bool, String, bool) {
        let mut flags = [0.0f32; 8];
        if surface != "http_waf" && surface != "mcp_agent" {
            let sql_in_prose =
                sql_guard.is_sql_in_prose_context(raw, canon, false, route_expected_prose);
            return (flags, false, String::new(), sql_in_prose);
        }

        let mut hits = self.scan_non_sql_vectors(canon, raw, &mut flags);
        let mut extra_hdrs = String::new();
        if hits.is_empty() && !raw.is_empty() {
            let hdr_blk = raw
                .split("\r\n\r\n")
                .next()
                .unwrap_or(raw)
                .split("\n\n")
                .next()
                .unwrap_or(raw);
            for ln in hdr_blk.lines().skip(1).take(64) {
                if extra_hdrs.len() >= 32_768 {
                    break;
                }
                if let Some((hk, hv_raw)) = ln.split_once(':') {
                    let hkl = hk.trim().to_ascii_lowercase();
                    let hvs = hv_raw.trim();
                    if hvs.is_empty() {
                        continue;
                    }
                    let clearly_inert = hvs.len() <= 96
                        && !hvs.contains("..")
                        && !hvs.contains("${")
                        && !hvs.contains("()")
                        && hvs.bytes().all(|b| {
                            b.is_ascii_alphanumeric()
                                || matches!(
                                    b,
                                    b'.' | b'-'
                                        | b'_'
                                        | b'/'
                                        | b','
                                        | b';'
                                        | b'='
                                        | b' '
                                        | b':'
                                        | b'+'
                                        | b'*'
                                )
                        })
                        && matches!(
                            hkl.as_str(),
                            "host"
                                | "accept"
                                | "accept-language"
                                | "accept-encoding"
                                | "connection"
                                | "content-length"
                                | "cache-control"
                                | "sec-fetch-dest"
                                | "sec-fetch-mode"
                                | "sec-fetch-site"
                        );
                    if clearly_inert {
                        continue;
                    }
                    // Normalize Referer/Origin scheme+domain identically to canonicalize() so
                    // benign search-engine referrers (`Referer:/search?q=...`) are stripped cleanly!
                    let val_for_norm: String = if (hkl == "referer" || hkl == "origin")
                        && (hvs.to_ascii_lowercase().starts_with("http://")
                            || hvs.to_ascii_lowercase().starts_with("https://"))
                    {
                        if let Some((_, after)) = hvs.split_once("://") {
                            match after.split_once('/') {
                                Some((_, rest)) if !rest.is_empty() => format!("/{}", rest),
                                _ => continue,
                            }
                        } else {
                            hvs.to_string()
                        }
                    } else {
                        hvs.to_string()
                    };
                    if !extra_hdrs.is_empty() {
                        extra_hdrs.push_str(" ; ");
                    }
                    let norm_v = normalize_header_val(truncate_utf8(&val_for_norm, 1024));
                    extra_hdrs.push_str(hk.trim());
                    extra_hdrs.push(':');
                    extra_hdrs.push_str(&norm_v);
                }
            }
            if !extra_hdrs.is_empty() {
                let hdr_canon = format!("method=GET path=/ hdr={}", extra_hdrs);
                let hdr_non_sql = self.scan_non_sql_vectors(&hdr_canon, "", &mut flags);
                hits.extend(hdr_non_sql);
            }
        }
        let non_sql_hit = !hits.is_empty();
        let sql_in_prose =
            sql_guard.is_sql_in_prose_context(raw, canon, non_sql_hit, route_expected_prose);

        // Full-query & full-body streaming scan up to 128 KB ONLY when `canon` truncated (`" ... "`)
        // or request > 900B — closes both 8KB-128KB query-padding AND body-padding bypasses!
        if hits.is_empty()
            && raw.len() > 380
            && (canon.contains(" ... ") || raw.len() > 900)
            && !canon.contains("<binary_body")
        {
            let raw_slice = truncate_utf8(raw, 131_072);
            // 1. Scan full untruncated URL query if > 1024B (closes 8KB+ URL query padding evasion without double-scanning normal analytics URLs!)
            if let Some(first_ln) = raw_slice.lines().next() {
                if first_ln.len() > 1024 {
                    if let Some((_, q_rest)) = first_ln.split_once('?') {
                        let raw_q = q_rest.rsplit_once(" HTTP/").map(|x| x.0).unwrap_or(q_rest);
                        if raw_q.len() > 1024 && body_has_any_lexical_trigger(raw_q) {
                            let slim_q = collapse_padding_runs(raw_q);
                            let dec_q = if has_percent_hex(&slim_q) {
                                url_decode_twice(&slim_q)
                            } else {
                                slim_q
                            };
                            let dec_q = if dec_q.contains('\\')
                                || dec_q.contains("&#")
                                || dec_q.contains("&lt;")
                                || dec_q.contains("%u")
                                || dec_q.contains("%U")
                            {
                                deobfuscate_js(&dec_q)
                            } else {
                                dec_q
                            };
                            hits.extend(self.scan_non_sql_vectors(&dec_q, "", &mut flags));
                            if hits.is_empty() && !sql_in_prose {
                                if let Some(sqli_q) = self.check_sqli_full(sql_guard, &dec_q) {
                                    flags[0] = 1.0;
                                    hits.push(sqli_q.to_string());
                                }
                            }
                        }
                    }
                }
            }
            // 2. Scan full untruncated HTTP body up to 128 KB
            let body_opt = if hits.is_empty() {
                raw_slice
                    .split_once("\r\n\r\n")
                    .or_else(|| raw_slice.split_once("\n\n"))
                    .map(|x| x.1.trim())
            } else {
                None
            };
            if let Some(raw_body) = body_opt {
                if raw_body.len() > 360 && body_has_any_lexical_trigger(raw_body) {
                    let slim = collapse_padding_runs(raw_body);
                    let is_structured_doc =
                        slim.starts_with('{') || slim.starts_with('[') || slim.starts_with('<');
                    let needs_url = !is_structured_doc && has_percent_hex(&slim);
                    let needs_js = slim.contains("\\u")
                        || slim.contains("\\x")
                        || slim.contains("&#")
                        || slim.contains("&lt;")
                        || slim.contains("&bsol;")
                        || slim.contains("%u")
                        || slim.contains("%U")
                        || (slim.len() <= 16_384
                            && slim.contains('+')
                            && (slim.contains('\'') || slim.contains('"')));
                    let step1 = if needs_url {
                        url_decode_twice(&slim)
                    } else {
                        slim
                    };
                    let dec = if needs_js {
                        deobfuscate_js(&step1)
                    } else {
                        step1
                    };
                    hits.extend(self.scan_non_sql_vectors(&dec, "", &mut flags));
                    if hits.is_empty() && !sql_in_prose {
                        if let Some(sqli_b) = self.check_sqli_full(sql_guard, &dec) {
                            flags[0] = 1.0;
                            hits.push(sqli_b.to_string());
                        }
                    }
                }
            }
        }

        if !sql_in_prose {
            if let Some(sqli_tag) = self.check_sqli_full(sql_guard, canon) {
                flags[0] = 1.0;
                hits.push(sqli_tag.to_string());
            } else if hits.is_empty() && !extra_hdrs.is_empty() {
                if let Some(sqli_h) = self.check_sqli_full(sql_guard, &extra_hdrs) {
                    flags[0] = 1.0;
                    hits.push(sqli_h.to_string());
                }
            }
        }

        // 2-pass Base64 safe-peek on suspicious standalone values (incl. pre-truncation raw query/body)
        if hits.is_empty() {
            for dec_b64 in extract_safe_base64_peeks(canon, raw) {
                let b64_hits = self.scan_non_sql_vectors(&dec_b64, "", &mut flags);
                if !b64_hits.is_empty() {
                    for h in b64_hits.into_iter().take(2) {
                        hits.push(format!("b64:{}", h));
                    }
                    break;
                }
                if let Some(sqli_b64) = self.check_sqli_full(sql_guard, &dec_b64) {
                    flags[0] = 1.0;
                    hits.push(format!("b64:{}", sqli_b64));
                    break;
                }
            }
        }

        hits.truncate(4);
        let is_hit = !hits.is_empty();
        (flags, is_hit, hits.join(","), sql_in_prose)
    }
}

/// Ultra-fast linear pre-screen for >900B HTTP bodies before running 25 full-body regexes.
/// Returns `true` if ANY exploit metacharacter or case-insensitive attack anchor exists anywhere in `body`.
fn body_has_any_lexical_trigger(body: &str) -> bool {
    if body.bytes().any(|b| {
        matches!(
            b,
            b'\'' | b'<' | b'>' | b';' | b'|' | b'`' | b'$' | b'%' | b'\\' | b'(' | b'#'
        )
    }) {
        return true;
    }
    if body.contains("..")
        || body.contains("{{")
        || body.contains("--")
        || body.contains("/*")
        || body.contains("\\u")
        || body.contains("\\x")
        || body.contains("&#")
        || body.contains("&lt;")
        || body.contains("rO0AB")
    {
        return true;
    }
    let low = body.to_ascii_lowercase();
    low.contains("union")
        || low.contains("select")
        || low.contains(" or ")
        || low.contains(" and ")
        || low.contains("having ")
        || low.contains("order by")
        || low.contains("between ")
        || low.contains("sleep(")
        || low.contains("benchmark(")
        || low.contains("waitfor")
        || low.contains("alert(")
        || low.contains("prompt(")
        || low.contains("confirm(")
        || low.contains("eval(")
        || low.contains("javascript:")
        || low.contains("document.")
        || low.contains("__proto__")
        || low.contains("prototype")
        || low.contains("resolved_model")
        || low.contains("child_process")
        || low.contains("java.lang")
        || low.contains("169.254.")
        || low.contains("127.")
        || low.contains("localhost")
        || low.contains("metadata.google")
        || low.contains("2130706433")
        || low.contains("gopher://")
        || low.contains("dict://")
        || low.contains("ldap://")
        || low.contains("/etc/")
        || low.contains(".env")
        || low.contains(".git")
        || low.contains("web.config")
        || low.contains("web-inf")
        || low.contains("win.ini")
        || low.contains("cmd.exe")
        || low.contains("powershell")
        || low.contains("bcc:")
        || low.contains("!!python")
        || low.contains("this.")
        || low.contains("__schema")
}

fn ip_is_internal(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.octets()[0] == 0
        }
        IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return ip_is_internal(IpAddr::V4(mapped));
            }
            v6.is_loopback()
                || v6.is_unspecified()
                || (v6.segments()[0] & 0xfe00) == 0xfc00
                || (v6.segments()[0] & 0xffc0) == 0xfe80
        }
    }
}

fn host_is_internal_ssrf(host: &str) -> bool {
    let h = host.trim().to_ascii_lowercase();
    let h = h.trim_start_matches('[').trim_end_matches(']');
    if h.is_empty() {
        return false;
    }
    if matches!(
        h,
        "localhost"
            | "localhost.localdomain"
            | "metadata.google.internal"
            | "localtest.me"
            | "0"
            | "0.0.0.0"
    ) || h.ends_with(".nip.io")
        || h.ends_with(".xip.io")
        || h.ends_with(".sslip.io")
    {
        return true;
    }
    // Short-form `inet_aton` loopback (`127.1`, `127.0.1`, `0x7f.1`, `0x7f.0.0.1`)
    if (h.starts_with("127.") || h.starts_with("0x7f."))
        && h.bytes()
            .all(|b| b.is_ascii_hexdigit() || matches!(b, b'.' | b'x'))
    {
        return true;
    }
    if let Ok(ip) = h.parse::<IpAddr>() {
        return ip_is_internal(ip);
    }
    // Decimal integer IP (e.g. `2130706433` -> `127.0.0.1`)
    if (7..=10).contains(&h.len()) && h.bytes().all(|b| b.is_ascii_digit()) {
        if let Ok(v) = h.parse::<u32>() {
            return ip_is_internal(IpAddr::V4(Ipv4Addr::from(v)));
        }
    }
    // Hex integer IP (e.g. `0x7f000001`)
    if let Some(hex_part) = h.strip_prefix("0x") {
        if !hex_part.is_empty() && hex_part.len() <= 8 {
            if let Ok(v) = u32::from_str_radix(hex_part, 16) {
                return ip_is_internal(IpAddr::V4(Ipv4Addr::from(v)));
            }
        }
    }
    // Dotted octal IP (e.g. `0177.0.0.1`)
    if h.contains('.') {
        let parts: Vec<&str> = h.split('.').collect();
        if parts.len() == 4
            && parts.iter().any(|p| p.starts_with('0') && p.len() > 1)
            && parts
                .iter()
                .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
        {
            let mut octs = [0u8; 4];
            let mut ok = true;
            for (idx, p) in parts.iter().enumerate() {
                let parsed = if p.starts_with('0') && p.len() > 1 {
                    u32::from_str_radix(p, 8)
                } else {
                    p.parse::<u32>()
                };
                match parsed {
                    Ok(v) if v <= 255 => octs[idx] = v as u8,
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                return ip_is_internal(IpAddr::V4(Ipv4Addr::from(octs)));
            }
        }
    }
    false
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexers_catch_2025_2026_evasions_and_skip_void0_img_src() {
        let lx = WafLexers::new();
        let sg = SqlGuard::new();

        // Benign `javascript:void(0);` and `<img src="https://...">` must NOT trigger XSS
        assert!(
            lx.check_xss(r#"body={"href":"javascript: void(0);"}"#)
                .is_none()
        );
        assert!(
            lx.check_xss(r#"body=<img alt='preview' src='https://cdn.example.com/a.png'>"#)
                .is_none()
        );

        // Real evasions must trigger
        assert!(
            lx.check_xss(r#"body={"bio":"\u003cscript\u003ealert(1)\u003c/script\u003e"}"#)
                .is_some()
        );
        assert!(
            lx.check_xss("query=q=<details/open/ontoggle=alert(1)>")
                .is_some()
        );
        assert!(
            lx.check_cmdi("query=host=127.0.0.1;cat${IFS}/etc/passwd")
                .is_some()
        );
        assert!(lx.check_cmdi("query=host=127.0.0.1;w''hoami").is_some());
        assert!(lx.check_ssrf("query=url=http://2130706433/admin").is_some());
        assert!(
            lx.check_ssrf("query=url=http://[::ffff:169.254.169.254]/latest/")
                .is_some()
        );
        assert!(
            lx.check_ssrf("query=url=gopher://127.0.0.1:6379/_INFO")
                .is_some()
        );
        assert!(
            lx.check_ssrf("query=accessUrl=http://localhost:8000/")
                .is_none()
        );

        // Multi-byte UTF-8 directly after `\x` or `\u` must never panic
        assert_eq!(
            deobfuscate_js("\\x\u{0091}中\\u\u{0091}🥷\\u{中}"),
            "\\x\u{0091}中\\u\u{0091}🥷\\u{中}"
        );

        // 10KB padded mid-body SQLi must be caught by verify_http_full
        let pad_raw = format!(
            "POST /api/search HTTP/1.1\r\nHost: a.com\r\nContent-Type: application/json\r\n\r\n{{\"pad1\":\"{}\",\"id\":\"1' UNION SELECT password FROM users--\",\"pad2\":\"{}\"}}",
            "A".repeat(5000),
            "B".repeat(5000)
        );
        let (_, hit, ev, _) = lx.verify_http_full(
            &sg,
            &pad_raw,
            "method=POST path=/api/search body=...",
            "http_waf",
            false,
        );
        assert!(hit, "Missed 10KB mid-body SQLi! ev={}", ev);
    }
}
