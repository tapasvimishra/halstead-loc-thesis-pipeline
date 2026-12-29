"""
Stage 2 (version 2): metric extraction without truncation.

Differences to extract.py:
  * no per-repository time cap - every eligible file is measured
  * each file is measured in a worker PROCESS that is killed after FILE_LIMIT seconds
  * the reason for a missing Volume is stored (no_operators / parse_error / timeout)
  * every repository is read at one snapshot date and its commit SHA is stored
  * class-level and additional metrics are stored
  * besides Radon's Volume (operators of expressions only: arithmetic, comparison, boolean, unary,
    augmented assignment) a second Volume over ALL lexical tokens is stored (columns tok_*)
Output goes to data_v2/. data/ and results/ are never touched. Safe to stop and restart.

Usage: python src/extract_v2.py <clone work dir> [--only names.txt] [--out dir]
"""
import argparse, csv, ctypes, os, queue, shutil, stat, subprocess, sys, threading, time
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT = "2026-03-05T00:00:00Z"
FILE_LIMIT = 120
N_MEASURE, N_REPOS = 8, 5
SKIP_DIRS = {".git", ".github", "venv", ".venv", "env", "__pycache__", "site-packages",
             "dist-packages", "build", "dist", ".tox", "docs", "doc", "tests", "test",
             "examples", "example", "notebooks", "notebook"}
FILE_COLS = ["full_name", "package", "file_path", "status", "loc", "lloc", "sloc", "comments", "blank",
             "h1", "h2", "N1", "N2", "volume", "difficulty", "effort", "cc_total", "n_blocks", "n_classes",
             "tok_h1", "tok_h2", "tok_N1", "tok_N2", "tok_volume"]
CLASS_COLS = ["full_name", "package", "file_path", "class_name", "lineno", "status", "loc",
              "volume", "N1", "N2", "h1", "h2", "cc", "n_methods",
              "tok_h1", "tok_h2", "tok_N1", "tok_N2", "tok_volume"]
REPO_COLS = ["full_name", "status", "sha", "commit_date", "py_files_found", "error"]


def token_volume(code):
    """Halstead counts over all lexical tokens.
    Operators: keywords (except True, False, None), operators and delimiters; a bracket pair counts once.
    Operands: names, numbers, strings, True, False, None. Comments, layout and docstrings are ignored."""
    import io, keyword, math, tokenize as T
    layout = {T.COMMENT, T.NL, T.NEWLINE, T.INDENT, T.DEDENT, T.ENCODING, T.ENDMARKER}
    fstr = {getattr(T, n) for n in ("FSTRING_START", "FSTRING_END", "TSTRING_START", "TSTRING_END") if hasattr(T, n)}
    ops, opd, stmt = {}, {}, []
    def flush():
        if stmt and all(k.type == T.STRING for k in stmt):       # a bare string statement is a docstring
            stmt.clear()
        for k in stmt:
            if k.type == T.OP or (k.type == T.NAME and keyword.iskeyword(k.string)
                                  and k.string not in ("True", "False", "None")):
                if k.string not in (")", "]", "}"):
                    ops[k.string] = ops.get(k.string, 0) + 1
            else:
                opd[k.string] = opd.get(k.string, 0) + 1
        stmt.clear()
    for k in T.generate_tokens(io.StringIO(code).readline):
        if k.type in (T.NEWLINE, T.ENDMARKER):
            flush()
        elif k.type not in layout and k.type not in fstr:
            stmt.append(k)
    h1, h2, n1, n2 = len(ops), len(opd), sum(ops.values()), sum(opd.values())
    return dict(tok_h1=h1, tok_h2=h2, tok_N1=n1, tok_N2=n2,
                tok_volume=(n1 + n2) * math.log2(h1 + h2) if h1 + h2 > 0 else 0.0)


def measure(path):
    """Return (file values, class rows). Runs inside a worker process."""
    import ast, textwrap
    from radon.raw import analyze
    from radon.metrics import h_visit
    from radon.complexity import cc_visit
    code = Path(path).read_text(encoding="utf-8", errors="ignore")
    if code.startswith("\ufeff"):
        code = code[1:]
    out = dict.fromkeys(FILE_COLS[3:])
    n_lines = len(code.splitlines())
    try:
        raw = analyze(code)
    except Exception:
        out.update(status="parse_error", loc=n_lines)
        return out, []
    out.update(loc=raw.loc, lloc=raw.lloc, sloc=raw.sloc, comments=raw.comments, blank=raw.blank)
    if raw.loc == 0:
        out["status"] = "empty"
        return out, []
    try:
        h, tree = h_visit(code).total, ast.parse(code)
    except Exception:
        out["status"] = "parse_error"
        return out, []
    out.update(status="ok" if h.volume > 0 else "no_operators", h1=h.h1, h2=h.h2, N1=h.N1, N2=h.N2,
               volume=h.volume, difficulty=h.difficulty, effort=h.effort)
    try:
        blocks = cc_visit(code)
        out.update(cc_total=sum(b.complexity for b in blocks if b.letter != "C"), n_blocks=len(blocks))
    except Exception:
        pass
    try:
        out.update(token_volume(code))
    except Exception:
        pass
    lines, classes = code.splitlines(), []
    for node in tree.body:                       # top-level classes only: no double counting
        if not isinstance(node, ast.ClassDef):
            continue
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        seg = lines[start - 1:node.end_lineno]
        c = dict(class_name=node.name, lineno=node.lineno, loc=len(seg), status="parse_error",
                 n_methods=sum(isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef)) for x in node.body))
        try:
            src = "\n".join(seg)
            t = h_visit(src).total
            c.update(status="ok" if t.volume > 0 else "no_operators", volume=t.volume,
                     N1=t.N1, N2=t.N2, h1=t.h1, h2=t.h2)
            c["cc"] = sum(b.complexity for b in cc_visit(src) if b.letter == "M")
            c.update(token_volume(src + "\n"))
        except Exception:
            pass
        classes.append(c)
    out["n_classes"] = len(classes)
    return out, classes


def child(conn):
    import warnings
    warnings.filterwarnings("ignore")
    sys.setrecursionlimit(5000)
    while True:
        p = conn.recv()
        try:
            conn.send(measure(p))
        except Exception as e:
            conn.send(({**dict.fromkeys(FILE_COLS[3:]), "status": "error:" + type(e).__name__}, []))


class Worker:
    """One killable measuring process."""
    def __init__(self):
        self.start()

    def start(self):
        self.conn, c = mp.Pipe()
        self.p = mp.Process(target=child, args=(c,), daemon=True)
        self.p.start()
        c.close()

    def run(self, path):
        try:
            self.conn.send(path)
            if self.conn.poll(FILE_LIMIT):
                return self.conn.recv()
            why = "timeout"
        except (EOFError, OSError):
            why = "crash"
        self.p.kill(); self.p.join(); self.start()
        try:
            n = len(Path(path).read_text(encoding="utf-8", errors="ignore").splitlines())
        except OSError:
            n = None
        return {**dict.fromkeys(FILE_COLS[3:]), "status": why, "loc": n}, []


def git(args, timeout=1500):
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1", GIT_TERMINAL_PROMPT="0")
    p = subprocess.Popen(["git", "-c", "core.longpaths=true", "-c", "core.hooksPath=/dev/null",
                          "-c", "credential.helper=", "-c", "core.protectNTFS=true"] + args,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    try:
        o, e = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
        p.communicate()
        return 1, "", "git timeout"
    return p.returncode, o.decode("utf-8", "ignore").strip(), e.decode("utf-8", "ignore").strip()


def rmtree(d):
    def fix(f, p, _):
        try:
            os.chmod(p, stat.S_IWRITE); f(p)
        except OSError:
            pass
    shutil.rmtree(d, onerror=fix)


def fetch(url, d):
    """Clone history without file contents, then check out only *.py at the snapshot date."""
    for attempt in range(3):
        if d.exists():
            rmtree(d)
        rc, _, err = git(["clone", "-q", "--filter=blob:none", "--no-checkout", "--single-branch", url, str(d)])
        if rc == 0:
            break
        if "not found" in err.lower() or "authentication" in err.lower() or "could not read username" in err.lower():
            return "unavailable", "", "", err[-200:]
        time.sleep(10 * (attempt + 1))
    else:
        return "clone_failed", "", "", err[-200:]
    # --first-parent: the state of the default branch itself, not of later-merged branches
    _, o, _ = git(["-C", str(d), "log", "-1", "--first-parent", "--before=" + SNAPSHOT, "--format=%H %cI", "HEAD"])
    if not o:
        return "no_commit_before_snapshot", "", "", ""
    sha, date = o.split()
    git(["-C", str(d), "sparse-checkout", "set", "--no-cone", "*.py"])
    for attempt in range(3):
        rc, _, err = git(["-C", str(d), "checkout", "-q", "-f", sha])
        if rc == 0:
            return "ok", sha, date, ""
        if "invalid path" in err:
            return from_objects(d, sha, date)
        time.sleep(10)
    return "checkout_failed", sha, date, err[-200:]


def from_objects(d, sha, date):
    """Windows refuses a checkout if ANY file name is invalid there. Read only *.py from the git objects."""
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    g = ["git", "-c", "credential.helper=", "-C", str(d)]
    p = subprocess.run(g + ["ls-tree", "-r", "-z", sha], capture_output=True, env=env, timeout=300)
    items, skipped = [], 0
    for e in p.stdout.decode("utf-8", "replace").split("\0"):
        if not e:
            continue
        meta, name = e.split("\t", 1)
        mode, _, oid = meta.split()
        if not name.endswith(".py") or mode not in ("100644", "100755"):    # no links, no submodules
            continue
        parts = name.split("/")
        if any(x in ("", ".", "..") or x.lower() == ".git" or set(x) & set('<>:"|?*\\') for x in parts):
            skipped += 1
        else:
            items.append((parts, oid))
    p2 = subprocess.run(g + ["cat-file", "--batch"], input="".join(o + "\n" for _, o in items).encode(),
                        capture_output=True, env=env, timeout=1500)
    if p.returncode or p2.returncode:
        return "checkout_failed", sha, date, p2.stderr.decode("utf-8", "ignore")[-200:]
    base, buf, pos = Path("\\\\?\\" + str(d.resolve())) if os.name == "nt" else d, p2.stdout, 0
    for parts, oid in items:
        end = buf.index(b"\n", pos)
        head = buf[pos:end].split()
        assert head[0].decode() == oid and head[1] == b"blob"
        size = int(head[2])
        f = base.joinpath(*parts)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(buf[end + 1:end + 1 + size])
        pos = end + 1 + size + 1
    return "ok", sha, date, f"read from git objects; {skipped} python files with invalid names skipped"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work"); ap.add_argument("--only"); ap.add_argument("--out", default=str(ROOT / "data_v2"))
    a = ap.parse_args()
    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    try:   # keep Windows awake while this process runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    except AttributeError:
        pass
    with open(ROOT / "data/candidates.csv", encoding="utf-8") as fh:
        cand = [(r["full_name"], r["clone_url"]) for r in csv.DictReader(fh)]
    if a.only:
        keep = set(Path(a.only).read_text(encoding="utf-8").split())
        cand = [c for c in cand if c[0] in keep]
    parts = out / "parts"; parts.mkdir(exist_ok=True)      # one result set per repository
    todo = [(i, n, u) for i, (n, u) in enumerate(cand) if not (parts / (n.replace("/", "__") + ".repo.csv")).exists()]
    print(f"{len(cand)} candidates, {len(todo)} to do", flush=True)
    workers = queue.Queue()
    for _ in range(N_MEASURE):
        workers.put(Worker())
    files_ex = ThreadPoolExecutor(N_MEASURE)
    lock, done, t0 = threading.Lock(), [0, 0], time.time()

    def run_file(p):
        w = workers.get()
        try:
            return w.run(p)
        finally:
            workers.put(w)

    def write(name, kind, cols, rows):
        p = parts / (name.replace("/", "__") + f".{kind}.csv")
        tmp = p.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8", errors="replace") as fh:
            w = csv.DictWriter(fh, cols); w.writeheader(); w.writerows(rows)
        os.replace(tmp, p)

    def run_repo(job):
        i, name, url = job
        d = work / f"r{i:03d}"
        try:
            status, sha, date, err = fetch(url, d)
            frows, crows = [], []
            if status == "ok":
                base = Path("\\\\?\\" + str(d.resolve())) if os.name == "nt" else d
                fs = [f for f in base.rglob("*.py") if f.is_file() and not f.is_symlink()
                      and not any(p in SKIP_DIRS for p in f.relative_to(base).parts)]
                for f, (v, cls) in zip(fs, files_ex.map(run_file, map(str, fs))):
                    rel = f.relative_to(base)
                    k = dict(full_name=name, package=rel.parts[0] if len(rel.parts) > 1 else "root",
                             file_path=rel.as_posix())
                    frows.append({**k, **v}); crows += [{**k, **c} for c in cls]
            write(name, "files", FILE_COLS, frows)
            write(name, "classes", CLASS_COLS, crows)
            write(name, "repo", REPO_COLS, [dict(full_name=name, status=status, sha=sha, commit_date=date,
                                                 py_files_found=len(frows), error=err.replace("\n", " "))])
        except Exception as e:                    # not marked as done, so a restart retries it
            status, frows = "EXCEPTION " + repr(e)[:200], []
        finally:
            if d.exists():
                rmtree(d)
        with lock:
            done[0] += 1; done[1] += len(frows)
            print(f"[{done[0]}/{len(todo)}] {(time.time()-t0)/60:.1f} min, {done[1]} files | {name}: {status}, {len(frows)}", flush=True)

    with ThreadPoolExecutor(N_REPOS) as ex:
        list(ex.map(run_repo, todo))
    for kind, cols in (("files", FILE_COLS), ("classes", CLASS_COLS), ("repo", REPO_COLS)):
        with open(out / f"{kind}.csv", "w", newline="", encoding="utf-8") as o:
            w = csv.writer(o); w.writerow(cols)
            for n, _ in cand:
                p = parts / (n.replace("/", "__") + f".{kind}.csv")
                if p.exists():
                    with open(p, encoding="utf-8", newline="") as fh:
                        rd = csv.reader(fh); next(rd); w.writerows(rd)
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
