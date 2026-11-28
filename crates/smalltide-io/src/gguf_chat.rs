//! Chat template Inkling-2-Mini — rendu Jinja2 du `tokenizer.chat_template` du GGUF,
//! fidèle au moteur jinja du build Unsloth (common/jinja/*) :
//!   - les balises {% generation %} / {% endgeneration %} sont des no-op (parser.cpp:219),
//!   - `raise_exception(msg)` lève une erreur,
//!   - `tojson` sérialise comme nlohmann::json (clés triées, séparateurs compacts,
//!     flottants avec décimale, échappement JSON standard).
//! G2 : render(messages=[user "Say hi in one word."], reasoning_effort="low")
//!     == artifacts/golden_c0/c0_golden.json:template_parity.chat_rendered (bit-exact).

use minijinja::value::Kwargs;
use minijinja::{Environment, Error, ErrorKind, Value};

/// Prépare le source du template : neutralise les balises `generation` (no-op llama.cpp).
fn preprocess(src: &str) -> String {
    src.replace("{%- generation -%}", "")
        .replace("{%- endgeneration -%}", "")
        .replace("{%- generation %}", "")
        .replace("{%- endgeneration %}", "")
}

// ---- sérialisation JSON façon nlohmann ----
fn escape_json(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn fmt_f64(f: f64) -> String {
    if f.is_finite() && f.fract() == 0.0 && f.abs() < 1e15 {
        format!("{:.1}", f) // nlohmann: 1.0 -> "1.0"
    } else {
        format!("{}", f) // shortest round-trip (Ryū), proche de Grisu
    }
}

fn ser(v: &Value, out: &mut String) {
    match v.kind() {
        minijinja::value::ValueKind::String => escape_json(v.as_str().unwrap_or(""), out),
        minijinja::value::ValueKind::Bool => out.push_str(if v.is_true() { "true" } else { "false" }),
        minijinja::value::ValueKind::None => out.push_str("null"),
        minijinja::value::ValueKind::Undefined => out.push_str("null"),
        minijinja::value::ValueKind::Number => {
            if let Some(i) = v.as_i64() {
                out.push_str(&i.to_string());
            } else {
                // f64 : affichage shortest round-trip
                let s = v.to_string();
                if let Ok(f) = s.parse::<f64>() {
                    out.push_str(&fmt_f64(f));
                } else {
                    out.push_str(&s);
                }
            }
        }
        minijinja::value::ValueKind::Seq | minijinja::value::ValueKind::Iterable => {
            out.push('[');
            if let Ok(it) = v.try_iter() {
                for (i, item) in it.enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    ser(&item, out);
                }
            }
            out.push(']');
        }
        minijinja::value::ValueKind::Map => {
            out.push('{');
            // nlohmann::json (std::map) : clés toujours triées
            let mut keys: Vec<String> = Vec::new();
            if let Ok(it) = v.try_iter() {
                for k in it {
                    keys.push(k.to_string());
                }
            }
            keys.sort();
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                escape_json(k, out);
                out.push(':');
                if let Ok(val) = v.get_attr(k) {
                    ser(&val, out);
                } else {
                    out.push_str("null");
                }
            }
            out.push('}');
        }
        _ => out.push_str("null"),
    }
}

fn tojson_filter(value: Value, kwargs: Kwargs) -> Result<Value, Error> {
    let _sort_keys: Option<bool> = kwargs.get("sort_keys")?; // nlohmann trie de toute façon
    let _separators: Option<Value> = kwargs.get("separators")?; // compact (",", ":")
    let mut s = String::new();
    ser(&value, &mut s);
    Ok(Value::from(s))
}

/// Conversion serde_json::Value -> minijinja::Value (JSON null -> None).
pub fn json_to_value(j: &serde_json::Value) -> Value {
    match j {
        serde_json::Value::Null => Value::from(()),
        serde_json::Value::Bool(b) => Value::from(*b),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Value::from(i)
            } else if let Some(u) = n.as_u64() {
                Value::from(u)
            } else {
                Value::from(n.as_f64().unwrap_or(0.0))
            }
        }
        serde_json::Value::String(s) => Value::from(s.as_str()),
        serde_json::Value::Array(a) => Value::from_iter(a.iter().map(json_to_value)),
        serde_json::Value::Object(m) => Value::from_pairs(
            m.iter().map(|(k, v)| (Value::from(k.as_str()), json_to_value(v))),
        ),
    }
}

fn raise_exception(msg: String) -> Result<Value, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, msg))
}

fn float_filter(v: Value) -> Result<Value, Error> {
    if let Some(i) = v.as_i64() {
        return Ok(Value::from(i as f64));
    }
    if let Some(s) = v.as_str() {
        return s
            .trim()
            .parse::<f64>()
            .map(Value::from)
            .map_err(|e| Error::new(ErrorKind::InvalidOperation, format!("float: {}", e)));
    }
    let s = v.to_string();
    s.parse::<f64>()
        .map(Value::from)
        .map_err(|_| Error::new(ErrorKind::InvalidOperation, "float: valeur non numérique"))
}

pub struct ChatTemplate {
    env: Environment<'static>,
}

impl ChatTemplate {
    pub fn from_gguf_template(src: &str) -> Result<ChatTemplate, String> {
        let mut env = Environment::new();
        env.add_function("raise_exception", raise_exception);
        env.add_filter("tojson", tojson_filter);
        env.add_filter("float", float_filter);
        let src = preprocess(src);
        env.add_template_owned("chat".to_string(), src)
            .map_err(|e| format!("compile template: {}", e))?;
        Ok(ChatTemplate { env })
    }

    /// `messages` / `tools` / `reasoning_effort` : Value minijinja (JSON via serde_json).
    pub fn render(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        reasoning_effort: Option<&Value>,
        add_generation_prompt: bool,
    ) -> Result<String, String> {
        let tmpl = self.env.get_template("chat").map_err(|e| e.to_string())?;
        let ctx = minijinja::context! {
            messages => messages.clone(),
            tools => tools.cloned().unwrap_or(Value::UNDEFINED),
            reasoning_effort => reasoning_effort.cloned().unwrap_or(Value::UNDEFINED),
            add_generation_prompt => add_generation_prompt,
        };
        tmpl.render(ctx).map_err(|e| format!("render: {}", e))
    }

    /// Convenience wrapper accepting `serde_json::Value` directly so callers avoid depending on `minijinja`.
    pub fn render_json(
        &self,
        messages: &serde_json::Value,
        tools: Option<&serde_json::Value>,
        effort: Option<&str>,
        add_generation_prompt: bool,
    ) -> Result<String, String> {
        let msgs_v = json_to_value(messages);
        let tools_v = tools.map(json_to_value);
        let effort_v = effort.map(Value::from);
        self.render(&msgs_v, tools_v.as_ref(), effort_v.as_ref(), add_generation_prompt)
    }
}
