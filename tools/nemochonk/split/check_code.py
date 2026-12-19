"""Run the answers of ncq_code.py (serve-<name>.out) against small tests.
  python3 check_code.py kl/serve-<name>.out ...   (needs g++ for the C++ question)"""
import re, subprocess, sys, tempfile, os, textwrap


def blocks(out):
    parts = re.split(r"^=== ", out, flags=re.M)[1:]
    res = []
    for p in parts:
        ans = p.split("[answer]", 1)[1] if "[answer]" in p else ""
        m = re.findall(r"```[a-zA-Z0-9+]*\n(.*?)```", ans, flags=re.S)
        res.append((p.splitlines()[0], m[0] if m else ans))
    return res


def run_py(code, test):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code + "\n\n" + textwrap.dedent(test))
    r = subprocess.run([sys.executable, f.name], capture_output=True, text=True, timeout=30)
    os.unlink(f.name)
    return (r.stdout + r.stderr).strip()


T_LRU = """
c = LRUCache(2); c.put(1, 1); c.put(2, 2); ok = [c.get(1) == 1]
c.put(3, 3); ok += [c.get(2) == -1]; c.put(4, 4); ok += [c.get(1) == -1, c.get(3) == 3, c.get(4) == 4]
c.put(3, 30); c.put(5, 5); ok += [c.get(4) == -1, c.get(3) == 30, c.get(5) == 5]
d = LRUCache(1); d.put(1, 1); d.put(1, 2); ok += [d.get(1) == 2]; d.put(2, 3); ok += [d.get(1) == -1, d.get(2) == 3]
print("PASS %d/%d" % (sum(ok), len(ok)))
"""
T_KANA = """
cases = [("カタカナ・ひらがなー漢字ABCヴヵヶ", "かたかな・ひらがなー漢字ABCゔゕゖ"), ("ァィゥ", "ぁぃぅ"),
         ("ｶﾀｶﾅ", "ｶﾀｶﾅ"), ("", ""), ("コーヒー", "こーひー"), ("ヷヸ", "ヷヸ")]
ok = [kata2hira(a) == b for a, b in cases]
print("PASS %d/%d" % (sum(ok), len(ok)), [a for (a, b), o in zip(cases, ok) if not o])
"""
T_DUR = """
good = {"1h30m": 5400, "45s": 45, "2h5s": 7205, "10m": 600, "1h2m3s": 3723, "0s": 0}
bad = ["", "5", "1x", "1m1m", "1s1m", "h", "m30", "1h30"]
ok = []
for s, v in good.items():
    try: ok.append(parse_duration(s) == v)
    except Exception: ok.append(False)
for s in bad:
    try: parse_duration(s); ok.append(False)
    except ValueError: ok.append(True)
    except Exception: ok.append(False)
print("PASS %d/%d" % (sum(ok), len(ok)))
"""
CPP_CASES = [("3 1 2", "2.0"), ("4 1 3 2", "2.5"), ("", "empty"), ("-5 -1", "-3.0"), ("7", "7.0"),
             ("2000000000 2000000000", "2000000000.0"), ("1\n2\n3\n4\n", "2.5")]


def run_cpp(code):
    d = tempfile.mkdtemp()
    src, exe = os.path.join(d, "m.cpp"), os.path.join(d, "m")
    open(src, "w").write(code)
    r = subprocess.run(["g++", "-std=c++17", "-O1", "-o", exe, src], capture_output=True, text=True)
    if r.returncode:
        return "COMPILE ERROR " + r.stderr[:300]
    ok = []
    for i, e in CPP_CASES:
        o = subprocess.run([exe], input=i, capture_output=True, text=True, timeout=10).stdout.strip()
        ok.append(o == e)
    return "PASS %d/%d" % (sum(ok), len(ok)) + ("" if all(ok) else " fail " + str([c for c, o in zip(CPP_CASES, ok) if not o]))


for path in sys.argv[1:]:
    bs = blocks(open(path, encoding="utf-8", errors="replace").read())
    print("##", path)
    for i, (head, code) in enumerate(bs):
        try:
            res = [lambda: run_py(code, T_LRU), lambda: run_py(code, T_KANA), lambda: run_cpp(code),
                   lambda: run_py(code, T_DUR)][i]()
        except Exception as e:  # noqa: BLE001
            res = "ERROR %r" % e
        print("  q%d %s | %s" % (i + 1, res.splitlines()[-1] if res else "(no output)", head[:60]))
