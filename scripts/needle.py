#!/usr/bin/env python3
"""needle.py MODEL_DIR OUT.ids TOKENS [long] | check META.json TEXT: a needle-in-a-haystack chat prompt of about TOKENS tokens: Python 3.12
standard-library sources (sorted file order) as the haystack, three facts ("Important fact to remember: the secret code
for the blue/red/green door is ...") at 10%, 50% and 90% depth, the question at the end (long: the codes, then a 400-word answer, for decode timing). Writes OUT.ids (token ids) and
OUT.json (codes, depths). `check OUT.json "answer text"` prints which codes the answer contains."""
import sys, os, json, glob
if sys.argv[1] == "check":
    meta = json.load(open(sys.argv[2])); ans = sys.argv[3]
    hits = {k: (v in ans) for k, v in meta["codes"].items()}
    print("needle %s: %d/3 %s" % (os.path.basename(sys.argv[2]), sum(hits.values()), hits)); sys.exit(0)
import jinja2, jinja2.sandbox, jinja2.ext
from tokenizers import Tokenizer
d, out, want = sys.argv[1], sys.argv[2], int(sys.argv[3])
tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
codes = {"blue": "4817-QUARTZ", "red": "9052-MARLIN", "green": "3376-HARBOR"}
facts = {k: "\n\nImportant fact to remember: the secret code for the %s door is %s.\n\n" % (k, v) for k, v in codes.items()}
q = ("\n\nAbove is a large collection of Python source files. Hidden in it are three sentences that begin with "
     "'Important fact to remember'. What are the secret codes for the blue door, the red door and the green door? "
     "Answer with the three codes only.")
if len(sys.argv) > 4 and sys.argv[4] == "long":
    q = q.replace("Answer with the three codes only.", "First give the three codes, then explain in detail, in at least 400 words, "
                  "what the last Python file in the collection does and how its main functions work.")
files = sorted(glob.glob("/usr/lib/python3.12/**/*.py", recursive=True))
budget = want - 400
pieces, n = [], 0
for f in files:
    try: t = "\n# ---- file: %s\n" % os.path.relpath(f, "/usr/lib/python3.12") + open(f, encoding="utf-8").read()
    except Exception: continue
    k = len(tok.encode(t, add_special_tokens=False).ids)
    if n + k > budget: continue
    pieces.append((t, k)); n += k
    if n > budget - 200: break
# facts at 10 %, 50 %, 90 % of the haystack's tokens (between files)
acc, marks, out_text = 0, {0.1: "blue", 0.5: "red", 0.9: "green"}, []
depth = {}
for t, k in pieces:
    for fr, col in list(marks.items()):
        if acc >= fr * n:
            out_text.append(facts[col]); depth[col] = acc; del marks[fr]
    out_text.append(t); acc += k
hay = "".join(out_text)
env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(jinja2.TemplateError(m))
env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False)
tpl = env.from_string(open(os.path.join(d, "chat_template.jinja")).read())
text = tpl.render(messages=[{"role": "user", "content": hay + q}], add_generation_prompt=True, enable_thinking=False)
ids = tok.encode(text, add_special_tokens=False).ids
open(out, "w").write(" ".join(map(str, ids)) + "\n")
open(out[:-4] + ".txt", "w").write(hay + q)
json.dump({"tokens": len(ids), "codes": codes, "depth_tokens": depth}, open(out[:-4] + ".json", "w"))
print(out, len(ids), depth)
