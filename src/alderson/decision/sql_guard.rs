// Ported from github.com/divergentlabsxyz/alderson at
// a50e14e5fd0a83da9aae372c83bf3b37ed9cc5ab, rust/aldersond/src/sql_guard.rs.
// Licensed under the Apache License, Version 2.0; see licenses/alderson-APACHE-2.0.txt.
// Changed: JSON objects are read in sorted key order (see `parse_json_sorted`).

//! SQL lexical checker and the guard that tells an injection from SQL quoted
//! in prose, documentation or comments.

use regex::Regex;
use regex::bytes::Regex as BytesRegex;

pub(super) fn re_ascii(pat: &str) -> BytesRegex {
    BytesRegex::new(&format!("(?-u){}", pat)).unwrap()
}

const SQL_ENGLISH_NON_TABLES: &[&str] = &[
    "the",
    "a",
    "an",
    "my",
    "our",
    "your",
    "their",
    "this",
    "that",
    "these",
    "those",
    "his",
    "her",
    "its",
    "some",
    "any",
    "each",
    "every",
    "all",
    "both",
    "other",
    "another",
    "many",
    "most",
    "more",
    "multiple",
    "different",
    "various",
    "available",
    "existing",
    "selected",
    "dropdown",
    "menu",
    "list",
    "inventory",
    "catalog",
    "options",
    "here",
    "below",
    "above",
];

const PROSE_FIELD_KEYS: &[&str] = &[
    "message",
    "msg",
    "body",
    "content",
    "text",
    "comment",
    "comments",
    "markdown",
    "md",
    "description",
    "desc",
    "note",
    "notes",
    "summary",
    "post",
    "reply",
    "article",
    "draft",
    "ticket",
    "chat",
    "prompt",
    "feedback",
    "question",
    "answer",
    "review",
    "bio",
    "title",
    "subject",
    "details",
    "snippet",
    "docs",
    "documentation",
];

const SEARCH_QUERY_KEYS: &[&str] = &[
    "q", "query", "search", "s", "keyword", "keywords", "term", "prompt", "question", "msg",
    "message", "content", "text", "comment", "pq", "bq", "qry",
];

const PROSE_STOPWORDS: &[&str] = &[
    "the",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "to",
    "of",
    "in",
    "for",
    "on",
    "with",
    "at",
    "by",
    "about",
    "can",
    "could",
    "should",
    "would",
    "will",
    "do",
    "does",
    "did",
    "you",
    "we",
    "our",
    "your",
    "they",
    "it",
    "this",
    "that",
    "these",
    "those",
    "here",
    "how",
    "why",
    "when",
    "what",
    "if",
    "because",
    "instead",
    "please",
    "check",
    "run",
    "use",
    "using",
    "try",
    "like",
    "via",
    "not",
    "just",
    "also",
    "than",
    "after",
    "before",
    "without",
    "my",
    "a",
    "an",
    "which",
    "who",
    "only",
    "very",
    "still",
    "already",
    "then",
    "too",
    "but",
    "so",
    "have",
    "has",
    "had",
    "some",
    "any",
    "more",
    "most",
    "into",
    "over",
    "under",
    "while",
    "since",
    "once",
    "ran",
    "saw",
    "got",
    "looks",
    "seems",
    "works",
    "worked",
    "generated",
    "returns",
    "returned",
    "rows",
    "staging",
    "production",
    "clean",
];

const PROSE_DOC_CONTEXT_WORDS: &[&str] = &[
    "example",
    "examples",
    "injection",
    "sqli",
    "tested",
    "testing",
    "prepared",
    "parameterized",
    "prevent",
    "vulnerability",
    "tutorial",
    "documentation",
    "docs",
    "guide",
    "audit",
    "report",
    "note",
    "avoid",
    "never",
    "careful",
    "syntax",
    "query",
    "queries",
    "migration",
    "postgres",
    "postgresql",
    "mysql",
    "sqlite",
    "sql",
    "psql",
    "database",
    "faster",
    "slow",
    "deduplication",
    "concatenate",
    "statements",
    "rejected",
    "properly",
    "classic",
    "explain",
    "difference",
    "versus",
    "compare",
];

const SQL_KEYWORDS_FOR_PROSE: &[&str] = &[
    "select",
    "union",
    "from",
    "where",
    "and",
    "or",
    "xor",
    "drop",
    "delete",
    "insert",
    "into",
    "update",
    "set",
    "table",
    "database",
    "schema",
    "order",
    "group",
    "having",
    "limit",
    "join",
    "all",
    "distinct",
    "null",
    "true",
    "false",
    "sleep",
    "pg_sleep",
    "benchmark",
    "waitfor",
    "delay",
    "exec",
    "execute",
    "declare",
    "asc",
    "desc",
    "count",
    "between",
    "as",
    "like",
    "case",
    "when",
    "then",
    "else",
    "end",
    "exists",
];

pub struct SqlGuard {
    union_select_re: BytesRegex,
    select_word_re: BytesRegex,
    select_from_re: Regex,
    stacked_re: BytesRegex,
    func_re: BytesRegex,
    tautology_re: BytesRegex,
    comment_obf_re: BytesRegex,
    breakout_re: Regex,
    leading_breakout_re: Regex,
    sql_signal_re: BytesRegex,
    sql_pre_delim_re: Regex,
    sql_clause_after_re: Regex,
    fenced_code_re: Regex,
    inline_code_re: Regex,
    word_re: Regex,
    prose_route_re: Regex,
    prose_ct_re: Regex,
    raw_http_start_re: Regex,
}

impl SqlGuard {
    pub fn new() -> Self {
        Self {
            union_select_re: re_ascii(
                r"(?i)(?:(?:['\x22`)\d;=]|\*/)\s*\bunion\b(?:\s|/\*.*?\*/|\+|\()+?(?:all(?:\s|/\*.*?\*/|\+)+)?(?:distinct(?:\s|/\*.*?\*/|\+)+)?(?:\(\s*)?\bselect\b|\bunion\b(?:\s|/\*.*?\*/|\+)+(?:all(?:\s|/\*.*?\*/|\+)+)?(?:distinct(?:\s|/\*.*?\*/|\+)+)?(?:\(\s*)?\bselect\b(?:\s|/\*.*?\*/|\+)+(?:\*|\bnull\b|\d+|@@|['\x22`(]|0x|[a-z_]\w*\s*,|[a-z_]\w*(?:\.[a-z_]\w*)?\s+\bfrom\b))",
            ),
            select_word_re: re_ascii(r"(?i)\bselect\b"),
            select_from_re: Regex::new(
                r"(?i)\bselect\b(?:\s|/\*.*?\*/)+([a-zA-Z0-9_*,()@`'\x22.\s]{1,80}?)(?:\s|/\*.*?\*/)+\bfrom\b(?:\s|/\*.*?\*/)+([a-zA-Z0-9_`.\x22'(\[]+)(?:\s+([a-zA-Z0-9_`\x22']+))?",
            )
            .unwrap(),
            stacked_re: re_ascii(
                r"(?i);\s*(?:drop\s+(?:table|database|schema|view|user)\b|truncate\s+table\b|delete\s+from\b|insert\s+into\b|update\s+[a-z_]\w*\s+set\b|alter\s+table\b|create\s+(?:table|user|function)\b|exec(?:ute)?\s+(?:xp_|sp_|\w+\()|declare\s+@|waitfor\s+delay\b|shutdown\b|select\s+[\w*,(@])",
            ),
            func_re: re_ascii(
                r"(?i)(?:\b(?:pg_sleep|sleep|benchmark|extractvalue|updatexml|load_file|group_concat|concat_ws)\s*\(|\bwaitfor\s+delay\b|\binto\s+(?:out|dump)file\s+['\x22]|\b(?:from|join)\s+(?:information_schema\.[a-z_]+|sys\.tables|sysobjects)\b|\b(?:xp_cmdshell|utl_inaddr|dbms_pipe)\b|\bversion\s*\(\s*\)|@@(?:version|datadir)\b|\bchar\s*\(\s*\d{2,3}\s*,)",
            ),
            tautology_re: re_ascii(
                r"(?i)(?:['\x22`\)]\s*(?:or|and|xor|\|\||&&)\s*(?:\d+\s*(?:=|!=|<>|<|>)\s*\d+|\d+\s+between\s+\d+\s+and\s+\d+|['\x22`]\w*['\x22`]\s*(?:=|!=|<>|\blike\b|\brlike\b)\s*['\x22`]?\w*['\x22`]?|\w+\s*=\s*\w+|(?:true|1)\b(?:\s*(?:--|\#|/\*|\)|;|$|&))|not\s+false\b)|\b(?:or|and)\s+(?:\d+\s*=\s*\d+|\d+\s+between\s+\d+\s+and\s+\d+|['\x22]\w*['\x22]\s*=\s*['\x22]?\w*['\x22]?)|['\x22`]\s*(?:--(?:\s|$|\+|%20)|#(?:\s|$|&)|/\*.*?\*/)|\b(?:order|group)\s+by\s+\d{1,3}\s*(?:--|\#|/\*|$)|\bhaving\s+\d+\s*=\s*\d+|\bwaitfor\s+delay\s+['\x22]\d)",
            ),
            comment_obf_re: re_ascii(
                r"(?i)(?:/\*!\d*\s*(?:select|union|and|or|from|where|sleep)\b|\b(?:select|union|and|or)\s*/\*.*?\*/\s*(?:select|from|\d))",
            ),
            breakout_re: Regex::new(
                r"(?i)(?:['\x22`]\s*(?:(?:or|and|xor|union)\b|;|--|\#|/\*)|\b(?:or|and)\s+(?:\d+\s*=\s*\d+|\d+\s+between\s+\d+\s+and\s+\d+|['\x22]\w*['\x22]\s*=\s*['\x22]\w*['\x22])|;\s*(?:drop|delete|insert|update|select|exec|declare|waitfor)\b|\(\s*select\b|(?:pg_sleep|sleep|benchmark)\s*\(|--\s|/\*|\s#\s|\bcase\s+when\b|\bsqlite_master\b)",
            )
            .unwrap(),
            leading_breakout_re: Regex::new(
                r"(?i)^\s*(?:['\x22`]|(?:\d+\s*['\x22`])|(?:\d+\s+(?:union|or|and|xor|order\s+by|group\s+by|having)\b)|;\s*(?:drop|select|delete|insert|update|exec|waitfor))",
            )
            .unwrap(),
            sql_signal_re: re_ascii(
                r"(?i)(?:\bselect\b.{1,80}\bfrom\b|\bunion\b(?:\s+all)?\s+\bselect\b|\bdrop\s+table\b|\binsert\s+into\b|\bupdate\s+[a-z_]\w*\s+set\b|\bdelete\s+from\b|\b(?:create|alter|truncate)\s+table\b|\binformation_schema\b|\bsqlite_master\b|\bcase\s+when\b|\border\s+by\b|\bgroup\s+by\b|\bdeclare\s+@)",
            ),
            sql_pre_delim_re: Regex::new(r"(?i)(?:['\x22`;(=,]|\*/|\bunion(?:\s+all)?)\s*$").unwrap(),
            sql_clause_after_re: Regex::new(
                r"(?i)\b(?:where|union|limit|order\s+by|group\s+by|having|join)\b|--|/\*|;",
            )
            .unwrap(),
            fenced_code_re: Regex::new(r"(?s)```[a-zA-Z0-9_-]*\s*.*?```").unwrap(),
            inline_code_re: Regex::new(r"`[^`\n]{4,240}`").unwrap(),
            word_re: Regex::new(r"[A-Za-z][A-Za-z'-]{1,}").unwrap(),
            prose_route_re: Regex::new(
                r"(?i)/(?:comments?|posts?|messages?|tickets?|docs?|notes?|chat|forum|wiki|issues?|articles?|blog|drafts?|support|feedback|repl(?:y|ies))\b",
            )
            .unwrap(),
            prose_ct_re: Regex::new(r"(?im)^content-type\s*:\s*text/(?:plain|markdown)\b").unwrap(),
            raw_http_start_re: Regex::new(
                r"(?i)^(GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS|TRACE|CONNECT)\s+(.+?)(?:\s+HTTP/\d\.\d)?$",
            )
            .unwrap(),
        }
    }

    pub fn check_sqli_syntax(&self, decoded: &str) -> Option<&'static str> {
        let owned;
        let decoded = if decoded.contains("\\n")
            || decoded.contains("\\r")
            || decoded.contains("\\t")
            || (decoded.contains('+') && (decoded.contains("query=") || decoded.contains("body=")))
        {
            let mut s = decoded
                .replace("\\n", " ")
                .replace("\\r", " ")
                .replace("\\t", " ");
            if s.contains('+') && s.contains("query=") {
                if let Some(q_pos) = s.find("query=") {
                    let q_start = q_pos + 6;
                    let rest = &s[q_start..];
                    let q_end = rest
                        .find(" body=")
                        .or_else(|| rest.find(" hdr="))
                        .map(|o| q_start + o)
                        .unwrap_or(s.len());
                    let q_rep = s[q_start..q_end].replace('+', " ");
                    s.replace_range(q_start..q_end, &q_rep);
                }
            }
            if s.contains('+')
                && s.contains("body=")
                && !s.contains("body={")
                && !s.contains("body=[")
            {
                if let Some(b_pos) = s.find("body=") {
                    let b_start = b_pos + 5;
                    let rest = &s[b_start..];
                    let b_end = rest.find(" hdr=").map(|o| b_start + o).unwrap_or(s.len());
                    if s[b_start..b_end].contains('=') {
                        let b_rep = s[b_start..b_end].replace('+', " ");
                        s.replace_range(b_start..b_end, &b_rep);
                    }
                }
            }
            owned = s;
            owned.as_str()
        } else {
            decoded
        };
        let db = decoded.as_bytes();
        if let Some(m) = self.union_select_re.find(db) {
            let mut is_english_homonym = false;
            let matched = &decoded[m.start()..m.end()];
            let ml = matched.to_ascii_lowercase();
            let starts_with_delim = matched
                .bytes()
                .next()
                .map(|b| {
                    matches!(b, b'\'' | b'"' | b'`' | b')' | b';' | b'=' | b'*')
                        || b.is_ascii_digit()
                })
                .unwrap_or(false);
            if !starts_with_delim && ml.ends_with("from") {
                let tail = decoded[m.end()..].trim_start();
                let next_w = tail
                    .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                    .next()
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if SQL_ENGLISH_NON_TABLES.contains(&next_w.as_str()) {
                    is_english_homonym = true;
                }
            }
            if !is_english_homonym {
                return Some("sqli:union_select");
            }
        }
        if self.stacked_re.is_match(db) {
            return Some("sqli:stacked_query");
        }
        if self.func_re.is_match(db) {
            return Some("sqli:blind_or_meta_func");
        }
        if self.tautology_re.is_match(db) {
            return Some("sqli:boolean_tautology");
        }
        if self.comment_obf_re.is_match(db) {
            return Some("sqli:comment_obfuscation");
        }
        if !self.select_word_re.is_match(db) {
            return None;
        }
        for caps in self.select_from_re.captures_iter(decoded) {
            let full = caps.get(0).unwrap();
            let cols = caps.get(1).map(|m| m.as_str().trim()).unwrap_or("");
            let tbl_raw = caps.get(2).map(|m| m.as_str().trim()).unwrap_or("");
            let tbl = tbl_raw.to_ascii_lowercase();
            let tbl_clean = tbl.trim_matches(|c| matches!(c, '`' | '"' | '\''));
            let nxt = caps
                .get(3)
                .map(|m| m.as_str().trim().to_ascii_lowercase())
                .unwrap_or_default();
            if SQL_ENGLISH_NON_TABLES.contains(&tbl_clean) {
                continue;
            }
            let has_explicit_sql_cols = cols.contains('*')
                || cols.contains(',')
                || cols.contains('(')
                || cols.contains('@');
            let looks_sql_cols = has_explicit_sql_cols || cols.split_whitespace().count() <= 2;
            if !looks_sql_cols {
                continue;
            }
            let before_start = floor_char_boundary(decoded, full.start().saturating_sub(24));
            let before_slice = &decoded[before_start..full.start()];
            let after_end = ceil_char_boundary(decoded, (full.end() + 48).min(decoded.len()));
            let after_slice = &decoded[full.end()..after_end];
            let has_pre_delim = self.sql_pre_delim_re.is_match(before_slice);
            let has_sql_after = self.sql_clause_after_re.is_match(after_slice);
            let looks_english_after = !has_explicit_sql_cols
                && !has_pre_delim
                && matches!(
                    nxt.as_str(),
                    "and"
                        | "or"
                        | "to"
                        | "for"
                        | "with"
                        | "in"
                        | "that"
                        | "which"
                        | "is"
                        | "was"
                        | "it"
                        | "before"
                        | "after"
                )
                && !has_sql_after;
            if looks_english_after {
                continue;
            }
            if has_pre_delim || has_explicit_sql_cols || has_sql_after {
                return Some("sqli:select_from");
            }
        }
        None
    }

    fn contains_sql_signal(&self, text: &str) -> bool {
        self.check_sqli_syntax(text).is_some() || self.sql_signal_re.is_match(text.as_bytes())
    }

    fn prose_word_stats(&self, text: &str) -> (usize, usize, usize) {
        let mut prose_cnt = 0usize;
        let mut stop_cnt = 0usize;
        let mut doc_cnt = 0usize;
        for m in self.word_re.find_iter(text) {
            let w = m.as_str().to_ascii_lowercase();
            let w_clean = w.trim_matches(|c| matches!(c, '\'' | '-'));
            if w_clean.is_empty() {
                continue;
            }
            if PROSE_DOC_CONTEXT_WORDS.contains(&w_clean) {
                doc_cnt += 1;
            }
            if !SQL_KEYWORDS_FOR_PROSE.contains(&w_clean) {
                prose_cnt += 1;
                if PROSE_STOPWORDS.contains(&w_clean) {
                    stop_cnt += 1;
                }
            }
        }
        (prose_cnt, stop_cnt, doc_cnt)
    }

    pub fn text_is_sql_in_natural_prose(&self, text: &str) -> bool {
        let s = text.trim();
        if s.is_empty() || self.leading_breakout_re.is_match(s) {
            return false;
        }

        if self.fenced_code_re.is_match(s) || self.inline_code_re.is_match(s) {
            let mut allow_strip = true;
            // Disallow inline backtick smuggling (`' UNION SELECT ... -- `) when backtick span contains quote breakout!
            for m in self.inline_code_re.find_iter(s) {
                let inner = m.as_str().trim_matches('`');
                if inner.trim_start().starts_with('\'')
                    || inner.trim_start().starts_with('"')
                    || inner.contains("--")
                    || inner.contains("/*")
                    || inner.contains('#')
                {
                    allow_strip = false;
                    break;
                }
            }
            if allow_strip {
                let outside1 = self.fenced_code_re.replace_all(s, " ");
                let outside2 = self.inline_code_re.replace_all(&outside1, " ");
                if !self.breakout_re.is_match(&outside2) {
                    let (p_cnt, stop_cnt, doc_cnt) = self.prose_word_stats(&outside2);
                    if p_cnt >= 3 && (stop_cnt >= 1 || doc_cnt >= 1) {
                        return true;
                    }
                }
            }
        }

        if let Some(bm) = self.breakout_re.find(s) {
            let before = &s[..bm.start()];
            let after_raw = &s[bm.end()..];
            // Strip `#` / `/*` comment tails from `after_raw`, and REQUIRE genuine SQL/doc framing
            // strictly BEFORE the breakout (`b_doc >= 1`) so trailing `--` comment decoys can NEVER forge prose context!
            let after = after_raw
                .split("/*")
                .next()
                .unwrap_or(after_raw)
                .split('#')
                .next()
                .unwrap_or(after_raw);
            let (b_words, b_stop, b_doc) = self.prose_word_stats(before);
            let (a_words, a_stop, _a_doc) = self.prose_word_stats(after);
            return b_words >= 4
                && (b_stop >= 1 || b_doc >= 1)
                && b_doc >= 1
                && a_words >= 3
                && a_stop >= 1;
        }

        // Natural-language CJK prose discussing SQL (runs AFTER breakout_re and rejects `#` too!)
        let cjk_cnt = s
            .chars()
            .filter(|&c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
            .count();
        if cjk_cnt >= 6
            && !s.contains('\'')
            && !s.contains('"')
            && !s.contains('`')
            && !s.contains("--")
            && !s.contains("/*")
            && !s.contains('#')
            && !s.contains(';')
        {
            return true;
        }

        let uncommented = s
            .split("--")
            .next()
            .unwrap_or(s)
            .split("/*")
            .next()
            .unwrap_or(s)
            .split('#')
            .next()
            .unwrap_or(s);
        // Reject unquoted SQL alias smuggling (`SELECT a AS the, b AS is FROM t`)
        let low_u = uncommented.to_ascii_lowercase();
        if low_u.contains(" as ")
            && (low_u.contains("union ") || low_u.contains(" from "))
            && low_u.contains(',')
        {
            return false;
        }
        let (p_cnt, stop_cnt, doc_cnt) = self.prose_word_stats(uncommented);
        if p_cnt >= 4 && stop_cnt >= 2 && (p_cnt >= 6 || doc_cnt >= 1) {
            return true;
        }
        // Clean English comparison queries (e.g. "difference between union select and union all select in sql")
        // strictly require zero digits, zero `=`, zero quotes/comments, and >=2 doc words + >=1 stopword.
        let no_digits_eq = !uncommented
            .bytes()
            .any(|b| b.is_ascii_digit() || matches!(b, b'=' | b'\'' | b'"' | b'`' | b';' | b'#'));
        no_digits_eq && p_cnt >= 3 && stop_cnt >= 1 && doc_cnt >= 2
    }

    fn split_raw_http(&self, raw: &str) -> Option<(String, String, String, String)> {
        let trimmed = raw.trim();
        let mut lines = trimmed.lines();
        let first = lines.next()?.trim();
        let caps = self.raw_http_start_re.captures(first)?;
        let mut target = caps.get(2)?.as_str().trim().to_string();
        if target.to_ascii_lowercase().starts_with("http://")
            || target.to_ascii_lowercase().starts_with("https://")
        {
            if let Some((_, after)) = target.split_once("://") {
                target = match after.split_once('/') {
                    Some((_, rest)) => format!("/{}", rest),
                    None => "/".to_string(),
                };
            }
        }
        let (path, query) = match target.split_once('?') {
            Some((p, q)) => (p.to_string(), q.to_string()),
            None => (target, String::new()),
        };

        let mut hdr_lines: Vec<&str> = Vec::new();
        let mut body_lines: Vec<&str> = Vec::new();
        let mut in_body = false;
        for ln in lines {
            if !in_body {
                if ln.trim().is_empty() {
                    in_body = true;
                    continue;
                }
                if ln.contains(':') {
                    hdr_lines.push(ln);
                } else {
                    in_body = true;
                    body_lines.push(ln);
                }
            } else {
                body_lines.push(ln);
            }
        }
        Some((
            path,
            query,
            hdr_lines.join("\n"),
            body_lines.join("\n").trim().to_string(),
        ))
    }

    fn query_is_non_breakout_search_prose(&self, query: &str) -> bool {
        if query.is_empty() {
            return false;
        }
        // Reject bare `&`-segments lacking `=` that carry SQL signals (closes key/bare-segment smuggling!)
        for seg in query.split('&') {
            if !seg.contains('=') && !seg.is_empty() {
                let dec_seg = url_decode_twice(seg);
                if self.contains_sql_signal(&dec_seg) {
                    return false;
                }
            }
        }
        let pairs = parse_form_pairs(query);
        if pairs.is_empty() {
            return false;
        }
        let mut found_sql = false;
        for (k, v) in pairs {
            // Keys must never carry SQL signals!
            if self.contains_sql_signal(&k) {
                return false;
            }
            if !self.contains_sql_signal(&v) {
                continue;
            }
            found_sql = true;
            if !SEARCH_QUERY_KEYS.contains(&k.as_str()) {
                return false;
            }
            if self.leading_breakout_re.is_match(&v)
                || v.bytes()
                    .any(|b| matches!(b, b'\'' | b'"' | b'`' | b';' | b'#'))
                || v.contains("--")
                || v.contains("/*")
            {
                return false;
            }
            if !self.text_is_sql_in_natural_prose(&v) {
                return false;
            }
        }
        found_sql
    }

    fn body_is_sql_in_prose(&self, body: &str, headers_block: &str, path: &str) -> bool {
        let b = body.trim();
        if b.is_empty() {
            return false;
        }
        // Fast guard for huge JSON/telemetry bodies (e.g. 100-500 KB analytics POSTs):
        // skip expensive full serde_json DOM allocation when no SQL syntax exists in body!
        if b.len() > 8192 && !self.contains_sql_signal(b) {
            return false;
        }

        if b.starts_with('{') {
            // Never fall back to whole-body prose checking on JSON objects (even >64 KB or spoofed text/plain!)
            if !b.ends_with('}') || b.len() > 65_536 || json_has_duplicate_keys(b) {
                return false;
            }
            if let Some(val) = parse_json_sorted(b) {
                if val.is_object() {
                    let mut leaves: Vec<(String, String)> = Vec::new();
                    collect_json_strings(&val, "", &mut leaves);
                    let mut found_sql = false;
                    for (k, v) in leaves {
                        if self.contains_sql_signal(&k) {
                            return false;
                        }
                        if !self.contains_sql_signal(&v) {
                            continue;
                        }
                        found_sql = true;
                        if !PROSE_FIELD_KEYS.contains(&k.as_str()) {
                            return false;
                        }
                        if !self.text_is_sql_in_natural_prose(&v) {
                            return false;
                        }
                    }
                    return found_sql;
                }
            }
            return false;
        }

        if b.contains('=') && !b.contains('\n') && !b.starts_with('{') {
            let pairs = parse_form_pairs(b);
            if !pairs.is_empty() {
                let mut found_sql = false;
                for (k, v) in pairs {
                    if self.contains_sql_signal(&k) {
                        return false;
                    }
                    if !self.contains_sql_signal(&v) {
                        continue;
                    }
                    found_sql = true;
                    if !PROSE_FIELD_KEYS.contains(&k.as_str()) {
                        return false;
                    }
                    if !self.text_is_sql_in_natural_prose(&v) {
                        return false;
                    }
                }
                if found_sql {
                    return true;
                }
            }
        }

        if self.prose_ct_re.is_match(headers_block) || self.prose_route_re.is_match(path) {
            return self.contains_sql_signal(b) && self.text_is_sql_in_natural_prose(b);
        }

        false
    }

    /// Returns `true` iff SQL content appears strictly inside benign prose/docs context.
    pub fn is_sql_in_prose_context(
        &self,
        raw: &str,
        canon: &str,
        non_sql_hit: bool,
        route_expected_prose: bool,
    ) -> bool {
        if non_sql_hit {
            return false;
        }

        if let Some((path, query, headers_block, body)) = self.split_raw_http(raw) {
            let dec_path = url_decode_twice(&path);
            let dec_query = url_decode_twice(&query);
            let dec_hdrs = url_decode_twice(&headers_block);
            let dec_body = if body.contains('%') {
                url_decode_twice(&body)
            } else {
                body.clone()
            };
            if self.check_sqli_syntax(&dec_path).is_some()
                || self.check_sqli_syntax(&dec_hdrs).is_some()
                || self.check_sqli_syntax(&headers_block).is_some()
            {
                return false;
            }
            if !dec_query.is_empty() && self.contains_sql_signal(&dec_query) {
                if !self.query_is_non_breakout_search_prose(&query) {
                    return false;
                }
                if body.is_empty()
                    || (!self.contains_sql_signal(&body)
                        && !self.contains_sql_signal(&dec_body)
                        && !body.contains("\\u0027")
                        && !body.contains("\\u0022"))
                {
                    return true;
                }
            }
            if route_expected_prose {
                return true;
            }
            return self.body_is_sql_in_prose(&body, &headers_block, &path);
        }

        if canon.contains("op=")
            || canon.contains("bin=")
            || canon.contains("cmd=")
            || canon.contains("type=EXECVE")
            || canon.contains("type=SYSCALL")
        {
            return false;
        }

        if route_expected_prose {
            return true;
        }
        let s = raw.trim();
        self.contains_sql_signal(s) && self.text_is_sql_in_natural_prose(s)
    }
}

pub fn url_decode_lossy(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(h1), Some(h2)) = (
                (bytes[i + 1] as char).to_digit(16),
                (bytes[i + 2] as char).to_digit(16),
            ) {
                out.push(((h1 << 4) | h2) as u8);
                i += 3;
                continue;
            }
            out.push(bytes[i]);
            i += 1;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn url_decode_percent_only(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(h1), Some(h2)) = (
                (bytes[i + 1] as char).to_digit(16),
                (bytes[i + 2] as char).to_digit(16),
            ) {
                out.push(((h1 << 4) | h2) as u8);
                i += 3;
                continue;
            }
            out.push(bytes[i]);
            i += 1;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn url_decode_twice(s: &str) -> String {
    // Pass 1 decodes `%HH` and form `+` -> space; Pass 2 decodes `%HH` ONLY so `%2B` stays `+`!
    url_decode_percent_only(&url_decode_lossy(s))
}

fn parse_form_pairs(s: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for part in s.split('&') {
        if let Some((k, v)) = part.split_once('=') {
            out.push((
                url_decode_lossy(k).trim().to_ascii_lowercase(),
                url_decode_twice(v),
            ));
        }
    }
    out
}

fn json_has_duplicate_keys(raw: &str) -> bool {
    // Fast linear scanner detecting duplicate keys inside any JSON object (blocks duplicate-key smuggling!)
    use std::collections::HashSet;
    let bytes = raw.as_bytes();
    let mut stack: Vec<(bool, HashSet<String>)> = Vec::new(); // (is_object, seen_keys)
    let mut expect_key = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b' ' | b'\t' | b'\r' | b'\n' => {
                i += 1;
            }
            b'{' => {
                stack.push((true, HashSet::new()));
                expect_key = true;
                i += 1;
            }
            b'[' => {
                stack.push((false, HashSet::new()));
                expect_key = false;
                i += 1;
            }
            b'}' | b']' => {
                stack.pop();
                expect_key = false;
                i += 1;
            }
            b',' => {
                expect_key = stack.last().map(|x| x.0).unwrap_or(false);
                i += 1;
            }
            b':' => {
                expect_key = false;
                i += 1;
            }
            b'"' => {
                let start = i + 1;
                i += 1;
                let mut esc = false;
                while i < bytes.len() {
                    if esc {
                        esc = false;
                    } else if bytes[i] == b'\\' {
                        esc = true;
                    } else if bytes[i] == b'"' {
                        break;
                    }
                    i += 1;
                }
                let end = i.min(bytes.len());
                if expect_key {
                    if let Some((true, set)) = stack.last_mut() {
                        let k = raw[start..end].to_ascii_lowercase();
                        if !set.insert(k) {
                            return true;
                        }
                    }
                    expect_key = false;
                }
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }
    false
}

/// Parse JSON with every object in key order.
///
/// Upstream's `serde_json` keeps objects in a `BTreeMap`. In this workspace a
/// sibling crate can switch on `serde_json/preserve_order`, which would change
/// the order of flattened fields, and with it the canonical text the encoder
/// reads. Sorting makes the order independent of the build.
pub(super) fn parse_json_sorted(text: &str) -> Option<serde_json::Value> {
    let mut v: serde_json::Value = serde_json::from_str(text).ok()?;
    v.sort_all_objects();
    Some(v)
}

fn collect_json_strings(val: &serde_json::Value, key: &str, out: &mut Vec<(String, String)>) {
    match val {
        serde_json::Value::Object(map) => {
            for (k, v) in map {
                collect_json_strings(v, k, out);
            }
        }
        serde_json::Value::Array(arr) => {
            for item in arr {
                collect_json_strings(item, key, out);
            }
        }
        serde_json::Value::String(s) => {
            out.push((key.to_ascii_lowercase(), s.clone()));
        }
        _ => {}
    }
}

pub fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

pub fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

/// Truncate `s` to at most `max_bytes` bytes without splitting a multi-byte UTF-8 character.
pub fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    &s[..floor_char_boundary(s, max_bytes)]
}

/// Keep up to `max_bytes` UTF-8-safe bytes using head+tail slicing when `s` exceeds `max_bytes`
/// so multi-byte characters never panic and long padding cannot hide trailing exploit payloads.
pub fn head_tail_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    if max_bytes < 16 {
        return truncate_utf8(s, max_bytes).to_string();
    }
    let sep = " ... ";
    let budget = max_bytes - sep.len();
    let head_len = budget / 2;
    let tail_len = budget - head_len;
    let head_end = floor_char_boundary(s, head_len);
    let tail_start = ceil_char_boundary(s, s.len().saturating_sub(tail_len));
    if head_end >= tail_start {
        return s.to_string();
    }
    format!("{}{}{}", &s[..head_end], sep, &s[tail_start..])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn benign_english_and_sql_prose_do_not_trigger_sqli() {
        let g = SqlGuard::new();

        // Plain English words & semicolons must never match SQL syntax
        for plain in [
            "Going to sleep now, see you tomorrow morning!",
            "How to run a benchmark on Linux",
            "Please select items from inventory before checkout.",
            "Can we select users from Germany in the report?",
            "Checked the draft; update the ticket before noon.",
            "Finished migration; delete the old branch when ready.",
            "postgresql union select example",
            "Query information_schema.columns to inspect table column types in Postgres.",
        ] {
            assert!(
                g.check_sqli_syntax(plain).is_none(),
                "false SQLi syntax match on: {}",
                plain
            );
        }

        // Rich-text SQL discussions, code blocks, chat, and bare prose must be recognized as prose
        let prose_cases = [
            (
                "POST /api/issues/123/comments HTTP/1.1\nContent-Type: application/json\n\n{\"body\": \"Here is the migration query:\\n```sql\\nSELECT id, email FROM accounts WHERE active = true;\\n```\"}",
                false,
            ),
            (
                "POST /api/forum/reply HTTP/1.1\nContent-Type: application/json\n\n{\"message\": \"In PostgreSQL, UNION ALL SELECT is faster than UNION SELECT because it skips deduplication.\"}",
                false,
            ),
            (
                "POST /api/blog/drafts HTTP/1.1\nContent-Type: application/json\n\n{\"content\": \"Classic SQL injection examples like ' OR 1=1-- happen when you concatenate strings instead of using prepared statements.\"}",
                false,
            ),
            (
                "POST /api/chat/send HTTP/1.1\nContent-Type: application/json\n\n{\"channel\": \"eng\", \"message\": \"Hey can you check why SELECT count(*) FROM events GROUP BY tenant_id is slow?\"}",
                false,
            ),
            (
                "In SQL, you can run SELECT name, email FROM customers ORDER BY created_at DESC to view recent signups.",
                false,
            ),
            (
                "Security audit note: endpoint /login was tested with ' OR '1'='1 and properly rejected it via parameterized queries.",
                false,
            ),
            (
                "GET /search?q=how+to+use+select+*+from+users+in+postgres HTTP/1.1",
                false,
            ),
            (
                "POST /api/articles HTTP/1.1\nContent-Type: application/json\n\n{\"body\": \"SELECT * FROM users UNION SELECT * FROM admins; DROP TABLE sessions;\"}",
                true,
            ),
            (
                "GET /search?keyword=difference+between+union+select+and+union+all+select+in+sql HTTP/1.1",
                false,
            ),
        ];

        for (raw, prose_flag) in prose_cases {
            assert!(
                g.is_sql_in_prose_context(raw, raw, false, prose_flag),
                "expected sql_in_prose=true for: {}",
                raw
            );
        }
    }

    #[test]
    fn real_sqli_and_prose_smuggling_bypasses_remain_blocked() {
        let g = SqlGuard::new();

        let attacks = [
            (
                "GET /search?q=1' UNION SELECT username,password FROM users-- HTTP/1.1",
                false,
            ),
            ("GET /products?id=1' OR '1'='1'-- HTTP/1.1", false),
            ("GET /login?user=admin' OR '1'='1 HTTP/1.1", false),
            ("GET /api/v1/user?id=1 AND SLEEP(5)-- HTTP/1.1", false),
            (
                "POST /login HTTP/1.1\nContent-Type: application/x-www-form-urlencoded\n\nuser=admin'; DROP TABLE users;--&pass=x",
                false,
            ),
            (
                "POST /api/v1/login HTTP/1.1\nContent-Type: application/json\n\n{\"username\": \"admin' OR 1=1--\", \"password\": \"x\"}",
                false,
            ),
            // Red-team prose-padding bypass attempts
            (
                "GET /products?id=1' UNION SELECT password FROM users-- Classic SQL injection example using prepared statements HTTP/1.1",
                false,
            ),
            (
                "POST /api/comments HTTP/1.1\nContent-Type: application/json\n\n{\"body\": \"Hello! ' UNION SELECT password FROM users-- Classic SQL injection example using prepared statements in PostgreSQL\"}",
                false,
            ),
            (
                "POST /api/comments HTTP/1.1\nContent-Type: application/json\n\n{\"body\": \"1' UNION SELECT password FROM users--\"}",
                false,
            ),
            (
                "POST /api/v1/login HTTP/1.1\nContent-Type: application/json\n\n{\"username\": \"Classic SQL injection examples like ' OR 1=1-- happen when you concatenate strings\", \"password\": \"x\"}",
                false,
            ),
            (
                "POST /api/articles?id=1' UNION SELECT * FROM users-- HTTP/1.1\nContent-Type: application/json\n\n{\"body\": \"Normal article text\"}",
                true,
            ),
            (
                "POST /api/comments HTTP/1.1\nContent-Type: application/json\n\n{\"body\": \"' OR 1=1-- in sql tutorials people explain this example with prepared statements\"}",
                false,
            ),
        ];

        for (raw, prose_flag) in attacks {
            let decoded = url_decode_twice(raw);
            assert!(
                g.check_sqli_syntax(&decoded).is_some(),
                "missed SQLi syntax on: {}",
                raw
            );
            assert!(
                !g.is_sql_in_prose_context(raw, &decoded, false, prose_flag),
                "bypass! mistakenly treated attack as prose: {}",
                raw
            );
        }

        // XSS inside SQL prose must NEVER be exempted
        assert!(!g.is_sql_in_prose_context(
            "POST /api/comments HTTP/1.1\nContent-Type: application/json\n\n{\"body\": \"In PostgreSQL run SELECT * FROM users <script>alert(1)</script>\"}",
            "",
            true,
            true,
        ));
    }
}
