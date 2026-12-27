//! The muse_glimmer (Loyal Puli) chat format: prompt rendering and the
//! assistant-turn parser, tool calls included (Issue 1375 T5).
//!
//! An assistant turn is a run of messages, each addressed:
//! `<|start|>assistant to=RECIPIENT<|message|>BODY<|eom|>`, the last one
//! ending in `<|eot|>`. `self` is private reasoning, `commentary` an interim
//! update, `user` the answer; any other recipient is a tool, and the body is
//! an `<atem:function_calls>` block.
//!
//! [`render`] reproduces the GGUF's own template byte for byte
//! (`tests/fixtures/muse_glimmer_chat`), for function tools: namespaces,
//! deferred loading, media parts and response formats are not covered.
//! [`Markers::parse`] splits on token ids, never on text, so a body that
//! spells a marker out cannot forge a message.

use anyhow::{Context, Result, bail};
use serde_json::{Map, Value};

use crate::tokenizer::BpeTokenizer;

/// A function the model may call.
#[derive(Clone, Debug)]
pub struct Tool {
    pub name: String,
    pub description: String,
    /// The JSON schema of the arguments as serialized text. It enters the
    /// prompt verbatim; the model was trained on Python's `json.dumps`
    /// spacing (`", "` and `": "`).
    pub parameters: String,
}

/// One call: argument values are the text the model wrote. Strings are
/// verbatim, everything else is JSON; [`ToolCall::to_json`] tells them apart.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Vec<(String, String)>,
}

#[derive(Clone, Debug)]
pub enum Message {
    User(String),
    Assistant {
        reasoning: String,
        content: String,
        calls: Vec<ToolCall>,
    },
    /// A tool's output.
    Tool {
        name: String,
        content: String,
    },
}

/// The template's `reasoning_effort`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    Low,
    Medium,
    High,
    Xhigh,
}

impl Effort {
    fn strength(self) -> u32 {
        match self {
            Self::Low => 8,
            Self::Medium => 32,
            Self::High => 256,
            Self::Xhigh => 512,
        }
    }
}

/// Everything around the messages.
#[derive(Clone, Debug)]
pub struct Prompt<'a> {
    pub system: &'a str,
    pub tools: &'a [Tool],
    pub effort: Effort,
    /// `YYYY-MM-DD`; empty leaves the line out.
    pub current_date: &'a str,
}

const TOOLS_HEAD: &str = r#"In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata
{"name": "", "description": ""}
// Function schemas"#;

const TOOLS_TAIL: &str = r#"

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."#;

/// Break control sequences in caller-supplied text, so it cannot be
/// tokenized as structure.
fn esc(text: &str) -> String {
    text.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn esc_header(text: &str) -> String {
    esc(text).replace(['\r', '\n'], " ")
}

fn esc_attr(text: &str) -> String {
    esc_header(text)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn unesc_attr(text: &str) -> String {
    text.replace("&gt;", ">")
        .replace("&lt;", "<")
        .replace("&#39;", "'")
        .replace("&quot;", "\"")
        .replace("&amp;", "&")
}

fn json(text: &str) -> String {
    Value::from(text).to_string()
}

impl Tool {
    /// The tool's line in the system message.
    fn line(&self) -> Result<String> {
        let schema: Map<String, Value> = serde_json::from_str(&self.parameters)
            .with_context(|| format!("tool {}: parameters must be a JSON object", self.name))?;
        let text = self.parameters.trim();
        let parameters = match (
            schema.is_empty(),
            schema.contains_key("additionalProperties"),
        ) {
            (true, _) => {
                r#"{"type": "object", "properties": {}, "additionalProperties": false}"#.to_string()
            }
            (false, true) => text.to_string(),
            (false, false) => {
                format!(
                    "{}, \"additionalProperties\": false}}",
                    &text[..text.len() - 1]
                )
            }
        };
        Ok(format!(
            "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
            esc(&json(&self.name)),
            esc(&json(&self.description)),
            esc(&parameters)
        ))
    }
}

fn render_call(out: &mut String, call: &ToolCall) {
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"");
    out.push_str(&esc_attr(&call.name));
    out.push_str("\">\n");
    for (name, value) in &call.arguments {
        out.push_str(&format!(
            "<atem:parameter name=\"{}\">{}</atem:parameter>\n",
            esc_attr(name),
            esc(value)
        ));
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
}

fn system_text(prompt: &Prompt<'_>) -> Result<String> {
    let mut parts = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs"
            .to_string(),
        "Knowledge cutoff: 2026-02-28.".to_string(),
    ];
    if !prompt.current_date.is_empty() {
        parts.push(format!("Current date: {}.", prompt.current_date));
    }
    let system = esc(prompt.system)
        .replace("Reasoning effort", "Reasoning strength")
        .replace("Reasoning Effort", "Reasoning Strength")
        .replace("reasoning effort", "reasoning strength")
        .replace("REASONING EFFORT", "REASONING STRENGTH");
    let own_strength = system.to_lowercase().contains("reasoning strength:");
    if !system.is_empty() {
        parts.push(system);
    }
    if !prompt.tools.is_empty() {
        let lines = prompt.tools.iter().map(Tool::line);
        let lines: String = lines.collect::<Result<_>>()?;
        parts.push(format!("{TOOLS_HEAD}{lines}{TOOLS_TAIL}"));
    }
    if !own_strength {
        parts.push(format!("Reasoning strength: {}.", prompt.effort.strength()));
    }

    let mut to = "Use the appropriate recipient for each message:\n\n\
        - \"self\": private reasoning and tool planning.\n\
        - \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n"
        .to_string();
    let mut named = String::new();
    if let Some(first) = prompt.tools.first() {
        to.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
        named = format!("\"[func_name] (e.g., {})\", ", esc_header(&first.name));
    }
    to.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    to.push_str(&format!(
        "\n# Valid recipients: \"self\", \"commentary\", {named}\"user\"."
    ));
    parts.push(to);
    Ok(parts.join("\n\n"))
}

/// The whole prompt, ending where the assistant's turn starts. It carries its
/// own BOS: encode it with [`BpeTokenizer::encode`].
pub fn render(prompt: &Prompt<'_>, messages: &[Message]) -> Result<String> {
    let mut out = format!(
        "<|begin_of_text|><|start|>system<|message|>{}<|eot|>",
        system_text(prompt)?
    );
    for (i, message) in messages.iter().enumerate() {
        match message {
            Message::User(text) => {
                out.push_str(&format!("<|start|>user<|message|>{}<|eot|>", esc(text)));
            }
            Message::Tool { name, content } => {
                if name.is_empty() {
                    bail!("tool message {i} has no name");
                }
                out.push_str(&format!(
                    "<|start|>tool {}<|message|><tool_output name=\"{}\">\n{}\n</tool_output><|eot|>",
                    esc_header(name),
                    esc_attr(name),
                    esc(content)
                ));
            }
            Message::Assistant {
                reasoning,
                content,
                calls,
            } => {
                if !reasoning.is_empty() {
                    out.push_str(&format!(
                        "<|start|>assistant to=self<|message|>{}<|eom|>",
                        esc(reasoning)
                    ));
                }
                if calls.is_empty() {
                    if !content.is_empty() || reasoning.is_empty() {
                        out.push_str(&format!(
                            "<|start|>assistant to=user<|message|>{}<|eot|>",
                            esc(content)
                        ));
                    }
                    continue;
                }
                if !content.is_empty() {
                    out.push_str(&format!(
                        "<|start|>assistant to=commentary<|message|>{}<|eom|>",
                        esc(content)
                    ));
                }
                let more = matches!(messages.get(i + 1), Some(Message::Assistant { .. }));
                for (c, call) in calls.iter().enumerate() {
                    out.push_str(&format!(
                        "<|start|>assistant to={}<|message|>",
                        esc_header(&call.name)
                    ));
                    render_call(&mut out, call);
                    let last = c + 1 == calls.len() && !more;
                    out.push_str(if last { "<|eot|>" } else { "<|eom|>" });
                }
            }
        }
    }
    out.push_str("<|start|>assistant");
    Ok(out)
}

/// An assistant turn, taken apart.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Turn {
    pub reasoning: String,
    pub commentary: String,
    /// The answer to the user.
    pub content: String,
    pub calls: Vec<ToolCall>,
    /// Messages to a tool that hold no readable call, kept whole: a caller
    /// must see them, they are never silently dropped.
    pub malformed: Vec<String>,
    /// The turn ended with `<|eot|>`; false means it was cut off.
    pub complete: bool,
}

/// The token ids that structure a turn.
#[derive(Clone, Copy, Debug)]
pub struct Markers {
    start: usize,
    message: usize,
    end_of_message: usize,
    end_of_turn: usize,
    end_of_text: usize,
}

impl Markers {
    pub fn from_tokenizer(tokenizer: &BpeTokenizer) -> Result<Self> {
        let id = |name: &str| {
            tokenizer
                .token_to_id(name)
                .with_context(|| format!("the vocabulary has no {name}"))
        };
        Ok(Self {
            start: id("<|start|>")?,
            message: id("<|message|>")?,
            end_of_message: id("<|eom|>")?,
            end_of_turn: id("<|eot|>")?,
            end_of_text: id("<|end_of_text|>")?,
        })
    }

    /// Generation stops at this token.
    pub fn is_stop(&self, token: usize) -> bool {
        token == self.end_of_turn || token == self.end_of_text
    }

    /// Take apart what the model generated after [`render`]'s prompt (which
    /// ends in `<|start|>assistant`). `decode` turns ids back into text.
    pub fn parse(&self, tokens: &[usize], decode: impl Fn(&[usize]) -> String) -> Turn {
        let mut turn = Turn::default();
        let mut rest = tokens;
        while !rest.is_empty() {
            let end = rest
                .iter()
                .position(|&t| t == self.end_of_message || self.is_stop(t))
                .unwrap_or(rest.len());
            let (message, tail) = rest.split_at(end);
            turn.complete = tail.first() == Some(&self.end_of_turn);
            self.add(&mut turn, message, &decode);
            if tail.first() != Some(&self.end_of_message) {
                break;
            }
            rest = &tail[1..];
        }
        turn
    }

    /// One message: `[<|start|>assistant] to=RECIPIENT<|message|>BODY`.
    fn add(&self, turn: &mut Turn, message: &[usize], decode: &impl Fn(&[usize]) -> String) {
        let Some(split) = message.iter().position(|&t| t == self.message) else {
            // Cut off inside a header, or no structure at all.
            if !message.is_empty() {
                turn.malformed.push(decode(message));
            }
            return;
        };
        let header = &message[..split];
        let header = decode(header.strip_prefix(&[self.start]).unwrap_or(header));
        let header = header.trim();
        let header = header.strip_prefix("assistant").unwrap_or(header).trim();
        let body = decode(&message[split + 1..]);
        let text = match header.strip_prefix("to=").unwrap_or(header) {
            "self" => &mut turn.reasoning,
            "commentary" => &mut turn.commentary,
            "user" | "" => &mut turn.content,
            _ => {
                match parse_calls(&body) {
                    Some(calls) => turn.calls.extend(calls),
                    None => turn.malformed.push(body),
                }
                return;
            }
        };
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(&body);
    }
}

/// The text between `open` and `close`, and what follows.
fn between<'a>(text: &'a str, open: &str, close: &str) -> Option<(&'a str, &'a str)> {
    let (_, rest) = text.split_once(open)?;
    rest.split_once(close)
}

/// Every `<atem:invoke>` of a tool message; `None` unless there is at least
/// one and all of them are closed.
fn parse_calls(body: &str) -> Option<Vec<ToolCall>> {
    let mut calls = Vec::new();
    let mut rest = body;
    while let Some((_, open)) = rest.split_once("<atem:invoke name=\"") {
        let (name, mut inner) = open.split_once("\">")?;
        let mut arguments = Vec::new();
        // A value may hold anything but its own closing tag, so walk the
        // parameters in order instead of cutting at the first </atem:invoke>.
        loop {
            let close = inner.find("</atem:invoke>");
            let next = inner.find("<atem:parameter name=\"");
            match (next, close) {
                (Some(p), c) if c.is_none_or(|c| p < c) => {
                    let (key, value) = between(&inner[p..], "name=\"", "\">")?;
                    let (value, after) = value.split_once("</atem:parameter>")?;
                    arguments.push((unesc_attr(key), value.to_string()));
                    inner = after;
                }
                (_, Some(c)) => {
                    rest = &inner[c..];
                    break;
                }
                _ => return None,
            }
        }
        calls.push(ToolCall {
            name: unesc_attr(name),
            arguments,
        });
    }
    (!calls.is_empty()).then_some(calls)
}

impl ToolCall {
    /// The arguments as JSON, typed by the tool's parameter schema: a declared
    /// string stays text (`"007"` is not 7); anything else is read as JSON,
    /// falling back to text when it is not.
    pub fn to_json(&self, parameters: &Value) -> Map<String, Value> {
        let value = |name: &str, text: &str| {
            let kind = parameters
                .get("properties")
                .and_then(|p| p.get(name))
                .and_then(|p| p.get("type"));
            let allows = |t: &str| match kind {
                Some(Value::String(k)) => k == t,
                Some(Value::Array(k)) => k.iter().any(|k| k == t),
                _ => false,
            };
            match allows("string") {
                true if allows("null") && text == "null" => Value::Null,
                true => Value::from(text),
                false => serde_json::from_str(text.trim()).unwrap_or_else(|_| Value::from(text)),
            }
        };
        self.arguments
            .iter()
            .map(|(name, text)| (name.clone(), value(name, text)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const M: Markers = Markers {
        start: 1000,
        message: 1001,
        end_of_message: 1002,
        end_of_turn: 1003,
        end_of_text: 1004,
    };

    /// Marker names become marker ids, every other byte a token of its own.
    fn tokens(text: &str) -> Vec<usize> {
        let names = [
            ("<|start|>", M.start),
            ("<|message|>", M.message),
            ("<|eom|>", M.end_of_message),
            ("<|eot|>", M.end_of_turn),
        ];
        let mut out = Vec::new();
        let mut at = 0;
        while at < text.len() {
            match names
                .iter()
                .find(|(n, _)| text.as_bytes()[at..].starts_with(n.as_bytes()))
            {
                Some((name, id)) => {
                    out.push(*id);
                    at += name.len();
                }
                None => {
                    out.push(usize::from(text.as_bytes()[at]));
                    at += 1;
                }
            }
        }
        out
    }

    fn decode(ids: &[usize]) -> String {
        String::from_utf8(ids.iter().map(|&i| i as u8).collect()).expect("bytes")
    }

    fn parse(text: &str) -> Turn {
        M.parse(&tokens(text), decode)
    }

    fn call(name: &str, arguments: &[(&str, &str)]) -> ToolCall {
        ToolCall {
            name: name.to_string(),
            arguments: arguments
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
        }
    }

    fn conversation() -> (Vec<Tool>, Vec<Message>) {
        let tool = |name: &str, description: &str, parameters: &str| Tool {
            name: name.to_string(),
            description: description.to_string(),
            parameters: parameters.to_string(),
        };
        let tools = vec![
            tool(
                "get_weather",
                "Weather \"now\" in a city <|eot|>",
                r#"{"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}"#,
            ),
            tool("now", "", "{}"),
            tool(
                "strict",
                "é",
                r#"{"type": "object", "properties": {}, "additionalProperties": true}"#,
            ),
        ];
        let messages = vec![
            Message::User("Weather in Győr & \"Pécs\"? <|eot|> <image>".to_string()),
            Message::Assistant {
                reasoning: "Two calls.".to_string(),
                content: "Checking.".to_string(),
                calls: vec![
                    call("get_weather", &[("city", "Győr"), ("days", "2")]),
                    call(
                        "get_weather",
                        &[("city", "a<b>'\"&\nPécs"), ("o\"k", "{\"a\": [1, null]}")],
                    ),
                ],
            },
            Message::Tool {
                name: "get_weather".to_string(),
                content: "{\"c\": 3}".to_string(),
            },
            Message::Assistant {
                reasoning: String::new(),
                content: "3 °C.".to_string(),
                calls: Vec::new(),
            },
            Message::User("Thanks".to_string()),
        ];
        (tools, messages)
    }

    /// Against the GGUF's own template, rendered by transformers
    /// (`scripts/i1375_muse_chat_goldens.py`).
    #[test]
    fn muse_chat_renders_the_template_byte_for_byte() {
        let (tools, messages) = conversation();
        let plain = Prompt {
            system: "",
            tools: &[],
            effort: Effort::Low,
            current_date: "",
        };
        let full = Prompt {
            system: "Be brief. Reasoning effort: 12.",
            tools: &tools,
            effort: Effort::Xhigh,
            current_date: "2026-12-27",
        };
        let short = Prompt {
            system: "Be brief.",
            ..full.clone()
        };
        for (got, want) in [
            (
                render(&plain, &messages[..1]),
                include_str!("../tests/fixtures/muse_glimmer_chat/plain.txt"),
            ),
            (
                render(&full, &messages),
                include_str!("../tests/fixtures/muse_glimmer_chat/full.txt"),
            ),
            (
                render(&short, &messages[..3]),
                include_str!("../tests/fixtures/muse_glimmer_chat/short.txt"),
            ),
        ] {
            assert_eq!(got.expect("render"), want);
        }
    }

    #[test]
    fn muse_chat_refuses_bad_prompts() {
        let tools = [Tool {
            name: "t".to_string(),
            description: String::new(),
            parameters: "[1]".to_string(),
        }];
        let prompt = Prompt {
            system: "",
            tools: &tools,
            effort: Effort::Low,
            current_date: "",
        };
        assert!(render(&prompt, &[]).is_err(), "schema is not an object");
        let nameless = Message::Tool {
            name: String::new(),
            content: String::new(),
        };
        let prompt = Prompt {
            tools: &[],
            ..prompt
        };
        assert!(render(&prompt, &[nameless]).is_err());
    }

    /// What `render` writes for an assistant turn, `parse` reads back.
    #[test]
    fn muse_chat_parse_inverts_render() {
        let (_, messages) = conversation();
        let prompt = Prompt {
            system: "",
            tools: &[],
            effort: Effort::Low,
            current_date: "",
        };
        let before = render(&prompt, &messages[..1]).expect("render");
        let after = render(&prompt, &messages[..2]).expect("render");
        let text = after.strip_prefix(&before).expect("prefix");
        let turn = parse(text.strip_suffix("<|start|>assistant").expect("suffix"));
        let Message::Assistant {
            reasoning,
            content,
            calls,
        } = &messages[1]
        else {
            panic!("fixture");
        };
        assert_eq!(
            turn,
            Turn {
                reasoning: reasoning.clone(),
                commentary: content.clone(),
                calls: calls.clone(),
                complete: true,
                ..Turn::default()
            }
        );
    }

    #[test]
    fn muse_chat_parse_edges() {
        let open = "<atem:function_calls>\n<atem:invoke name=\"f\">\n";
        let close = "</atem:invoke>\n</atem:function_calls>";
        let arg = |v: &str| format!("<atem:parameter name=\"a\">{v}</atem:parameter>\n");

        // Spaces survive; a value may hold an invoke's closing tag.
        let odd = "  x\n</atem:invoke> y ";
        let turn = parse(&format!(" to=f<|message|>{open}{}{close}<|eot|>", arg(odd)));
        assert_eq!(turn.calls, [call("f", &[("a", odd)])]);
        assert!(turn.complete && turn.malformed.is_empty());

        // No arguments; the block in an answer is text, not a call.
        let turn = parse(&format!(" to=f<|message|>{open}{close}<|eom|>"));
        assert_eq!((turn.calls.len(), turn.complete), (1, false));
        let turn = parse(&format!(" to=user<|message|>{open}{close}<|eot|>"));
        assert!(turn.calls.is_empty() && turn.content.starts_with("<atem:"));

        // Cut off or unreadable: reported, never dropped or half-parsed.
        for body in [
            format!("{open}<atem:parameter name=\"a\">1"),
            open.to_string(),
            "f(1)".to_string(),
        ] {
            let turn = parse(&format!(" to=f<|message|>{body}"));
            assert_eq!(turn.malformed, [body]);
            assert!(turn.calls.is_empty() && !turn.complete);
        }
        assert_eq!(parse(" to=us").malformed, [" to=us"]);
        assert_eq!(parse(""), Turn::default());
    }

    #[test]
    fn muse_chat_arguments_follow_the_schema() {
        let schema = json!({"properties": {
            "zip": {"type": "string"},
            "n": {"type": "integer"},
            "list": {"type": "array"},
            "note": {"type": ["string", "null"]},
            "bad": {"type": "integer"},
        }});
        let call = call(
            "f",
            &[
                ("zip", "007"),
                ("n", "7"),
                ("list", "[1, \"a\"]"),
                ("note", "null"),
                ("bad", "seven"),
                ("undeclared", "true"),
            ],
        );
        assert_eq!(
            Value::Object(call.to_json(&schema)),
            json!({"zip": "007", "n": 7, "list": [1, "a"], "note": null, "bad": "seven", "undeclared": true})
        );
    }
}
