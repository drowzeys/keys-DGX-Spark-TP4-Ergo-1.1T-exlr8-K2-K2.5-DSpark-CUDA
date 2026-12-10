# mkchat.py MODEL_DIR OUT.ids "user message" [think 0|1]: one chat prompt (the serve's template) as token ids
import sys, os, json, jinja2, jinja2.sandbox, jinja2.ext
from tokenizers import Tokenizer
d, out, msg = sys.argv[1], sys.argv[2], sys.argv[3]
think = len(sys.argv) > 4 and sys.argv[4] == "1"
tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(jinja2.TemplateError(m))
env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False)
t = env.from_string(open(os.path.join(d, "chat_template.jinja")).read())
text = t.render(messages=[{"role": "user", "content": msg}], add_generation_prompt=True, enable_thinking=think)
ids = tok.encode(text, add_special_tokens=False).ids
open(out, "w").write(" ".join(map(str, ids)) + "\n")
print(out, len(ids))
