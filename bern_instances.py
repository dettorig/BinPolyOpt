"""
Bernasconi (low autocorrelation binary sequence) instances from POLIP / MINLPLib.

Each instance is a multilinear polynomial in 0/1 variables x_1..x_n:
    min  sum_e c_e prod_{v in e} x_v  +  sum_v l_v x_v  +  const
Monomials of degree >= 2 are the hyperedges of G = (V, E).

Data layout (created on first use):
    bern_data/polip/<name>.pip.gz, <name>.sol.gz, <name>.php   (POLIP)
    bern_data/minlplib/<mname>.pip, <mname>.p1.sol              (MINLPLib)
    bern_data/minlplib_instancedata.csv
    bern_data/references.json                                    (merged bounds)
"""
import csv
import gzip
import json
import os
import re
import time
import urllib.request
from dataclasses import dataclass, field

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bern_data")
POLIP_URL = "https://polip.zib.de"
MINLPLIB_URL = "https://www.minlplib.org"

# The 44 distinct instances (POLIP lists bernasconi.20.15 twice, same file).
INSTANCES = [
    (20, 3), (20, 5), (20, 10), (20, 15),
    (25, 3), (25, 6), (25, 13), (25, 19), (25, 25),
    (30, 4), (30, 8), (30, 15), (30, 23), (30, 30),
    (35, 4), (35, 9), (35, 18), (35, 26), (35, 35),
    (40, 5), (40, 10), (40, 20), (40, 30), (40, 40),
    (45, 5), (45, 11), (45, 23), (45, 34), (45, 45),
    (50, 6), (50, 13), (50, 25), (50, 38), (50, 50),
    (55, 6), (55, 14), (55, 28), (55, 41), (55, 55),
    (60, 8), (60, 15), (60, 30), (60, 45), (60, 60),
]


def polip_name(n, r):
    return f"bernasconi.{n}.{r}"


def minlplib_name(n, r):
    # 35-35 was corrected in MINLPLib (binary conditions were missing in the original file)
    base = f"autocorr_bern{n}-{r:02d}"
    return base + "fix" if (n, r) == (35, 35) else base


def short_name(n, r):
    return f"bern{n}.{r}"


@dataclass
class Instance:
    name: str                 # e.g. "bern20.5"
    n: int                    # number of vertices (original variables)
    edges: list               # list of tuples of 1-based vertex indices (|e| >= 2), sorted
    cost: list                # c_e, aligned with edges
    lin: dict = field(default_factory=dict)   # v -> l_v
    const: float = 0.0
    ref: dict = field(default_factory=dict)   # reference bounds, see build_references()

    @property
    def m(self):
        return len(self.edges)

    def evaluate(self, x):
        """Objective value of a 0/1 vector x (dict or list indexed 1..n)."""
        val = self.const + sum(c * x[v] for v, c in self.lin.items())
        for e, c in zip(self.edges, self.cost):
            if all(x[v] for v in e):
                val += c
        return val


# ----------------------------------------------------------------------------- download

def _fetch(url, path, retries=5, required=True):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                data = resp.read()
            with open(path, "wb") as fh:
                fh.write(data)
            return path
        except Exception as exc:
            last = exc
            time.sleep(2 * (attempt + 1))
    if required:
        raise RuntimeError(f"could not download {url}: {last}")
    print(f"  [warn] could not download {url}: {last}")
    return None


def download_all(verbose=True):
    """Download POLIP and MINLPLib files for all instances (skips files already present)."""
    _fetch(f"{MINLPLIB_URL}/instancedata.csv", os.path.join(DATA_DIR, "minlplib_instancedata.csv"))
    _fetch(f"{POLIP_URL}/polip.php", os.path.join(DATA_DIR, "polip_listing.html"))
    for n, r in INSTANCES:
        p, m = polip_name(n, r), minlplib_name(n, r)
        base = f"{POLIP_URL}/autocorrelated_sequences/{p}"
        _fetch(f"{base}.pip.gz", os.path.join(DATA_DIR, "polip", f"{p}.pip.gz"))
        _fetch(f"{base}.sol.gz", os.path.join(DATA_DIR, "polip", f"{p}.sol.gz"), required=False)
        _fetch(f"{base}.php", os.path.join(DATA_DIR, "polip", f"{p}.php"), required=False)
        _fetch(f"{MINLPLIB_URL}/pip/{m}.pip", os.path.join(DATA_DIR, "minlplib", f"{m}.pip"))
        # not every instance has a published point
        _fetch(f"{MINLPLIB_URL}/sol/{m}.p1.sol", os.path.join(DATA_DIR, "minlplib", f"{m}.p1.sol"),
               retries=2, required=False)
        if verbose:
            print(f"  downloaded {short_name(n, r)}")


# ----------------------------------------------------------------------------- parsing

# variables: POLIP uses x#k and objective variable z; MINLPLib uses bk and objvar
#            (the corrected autocorr_bern35-35fix mixes b1 with x2..x35)
_TOKEN = re.compile(r"[+-]|x#\d+|\b[bx]\d+\b|\bz\b|\bobjvar\b"
                    r"|\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?")


def _var_index(tok):
    return int(tok[2:]) if tok.startswith("x#") else int(tok[1:])


def _parse_polynomial(expr):
    """Parse '+64 x#1 x#2 -32 x#3 ... -1 z' into ({frozenset: coef}, z_coef, const)."""
    terms, zcoef, const = {}, 0.0, 0.0
    sign, coef, vars_, started = 1.0, None, [], False

    def flush():
        nonlocal zcoef, const
        if not started:
            return
        c = sign * (1.0 if coef is None else coef)
        if c == 0:
            return
        if vars_ in (["z"], ["objvar"]):
            zcoef += c
        elif not vars_:
            const += c
        else:
            key = frozenset(_var_index(v) for v in vars_)
            assert len(key) == len(vars_), "repeated variable in a monomial"
            terms[key] = terms.get(key, 0.0) + c

    for tok in _TOKEN.findall(expr):
        if tok in "+-":
            flush()
            sign, coef, vars_, started = (1.0 if tok == "+" else -1.0), None, [], True
        elif tok[0] in "xbzo":
            started = True
            vars_.append(tok)
        else:
            started = True
            coef = float(tok)
    flush()
    return terms, zcoef, const


def parse_pip(text):
    """
    Parse a Bernasconi PIP file. Expected structure:
        Minimize  obj: +1 z
        Subject to  <name>: -1 z + P(x) <= rhs
    Returns ({frozenset(vertices): coef}, const) for  min P(x) - rhs.
    """
    text = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("\\"))
    assert "^" not in text, "powers not supported"
    low = text.lower()
    i_obj, i_st, i_bnd = low.index("minimize"), low.index("subject to"), low.index("bounds")
    obj = text[i_obj:i_st].split(":", 1)[1]
    o_terms, o_z, o_const = _parse_polynomial(obj)
    assert not o_terms and o_z == 1.0 and o_const == 0.0, "objective must be the objective variable"

    cons = text[i_st + len("subject to"):i_bnd]
    cons_body = cons.split(":", 1)[1]
    m = re.search(r"(<=|>=|=)\s*([-+]?\d+\.?\d*(?:[eE][+-]?\d+)?)", cons_body)
    sense, rhs = m.group(1), float(m.group(2))
    assert sense == "<=", "expected  -z + P(x) <= rhs"
    terms, zc, const = _parse_polynomial(cons_body[:m.start()])
    assert zc == -1.0, "expected coefficient -1 on z"
    # -z + P(x) + const <= rhs  <=>  z >= P(x) + const - rhs
    return terms, const - rhs


def _read_text(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return fh.read()


def _terms_to_instance(name, n, terms, const):
    edges, cost, lin = [], [], {}
    for key in sorted(terms, key=lambda k: (len(k), sorted(k))):
        c = terms[key]
        if c == 0:
            continue
        if len(key) == 1:
            (v,) = tuple(key)
            lin[v] = lin.get(v, 0.0) + c
        else:
            edges.append(tuple(sorted(key)))
            cost.append(c)
    return Instance(name=name, n=n, edges=edges, cost=cost, lin=lin, const=const)


def read_sol(path):
    """Read a POLIP .sol (x0.. 0-based) or MINLPLib .sol (b1.., nonzeros only). Returns {var_name: value}."""
    vals = {}
    for line in _read_text(path).splitlines():
        parts = line.split()
        if len(parts) >= 2 and re.fullmatch(r"x\d+|b\d+", parts[0]):
            try:
                vals[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return vals


# ----------------------------------------------------------------------------- references

def _polip_page_values(path):
    t = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", _read_text(path)))
    def grab(label):
        m = re.search(label + r"\s+(-?\d+\.?\d*(?:[eE][+-]?\d+)?)", t)
        return float(m.group(1)) if m else None
    return grab("Best known objective"), grab("Best known bound")


def _polip_listing_values():
    """Fallback: (best primal, best dual) from the POLIP overview table, keyed by POLIP name."""
    path = os.path.join(DATA_DIR, "polip_listing.html")
    if not os.path.exists(path):
        return {}
    out = {}
    for row in re.findall(r"<tr.*?</tr>", _read_text(path), re.S):
        links = re.findall(r'href="[^"]*/(bernasconi\.[\d.]+?)\.php"', row)
        if not links:
            continue
        cells = [re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<td.*?</td>", row, re.S)]
        def f(s):
            try:
                return float(s)
            except ValueError:
                return None
        out.setdefault(links[0], (f(cells[-2]), f(cells[-1])))
    return out


def _minlplib_values():
    path = os.path.join(DATA_DIR, "minlplib_instancedata.csv")
    rows = list(csv.reader(open(path, encoding="utf-8"), delimiter=";"))
    head = rows[0]
    out = {}
    for r in rows[1:]:
        if r and r[0].startswith("autocorr"):
            d = dict(zip(head, r))
            def f(k):
                try:
                    return float(d.get(k, ""))
                except ValueError:
                    return None
            out[r[0]] = (f("primalbound"), f("dualbound"))
    return out


def _equivalent_polynomials(t1, c1, t2, c2):
    """Identical, or equal up to a relabelling of the variables (needed for bern35.35, whose
    corrected MINLPLib version permutes the variables). Returns 'identical'/'isomorphic'/None."""
    if t1 == t2 and abs(c1 - c2) < 1e-9:
        return "identical"
    if len(t1) != len(t2) or abs(c1 - c2) > 1e-9:
        return None
    import networkx as nx
    from networkx.algorithms import isomorphism as iso

    def graph(t):
        G = nx.Graph()
        for k, c in t.items():
            if len(k) == 1:
                G.add_node(next(iter(k)), lin=c)
            elif len(k) == 2:
                a, b = sorted(k)
                G.add_edge(a, b, w=c)
        return G

    gm = iso.GraphMatcher(graph(t1), graph(t2),
                          node_match=lambda a, b: a.get("lin") == b.get("lin"),
                          edge_match=lambda a, b: a["w"] == b["w"])
    for mp in gm.isomorphisms_iter():
        if all(t2.get(frozenset(mp[v] for v in k)) == c for k, c in t1.items()):
            return "isomorphic"
    return None


def build_references(verbose=True):
    """
    Merge POLIP and MINLPLib bounds after checking the two files define the same polynomial.
    best_primal = min of primals (minimisation), best_dual = max of duals.
    Also evaluates the published best-known points in our objective as a sanity check.
    """
    mlib = _minlplib_values()
    listing = _polip_listing_values()
    refs = {}
    for n, r in INSTANCES:
        p, m, s = polip_name(n, r), minlplib_name(n, r), short_name(n, r)
        t_p, c_p = parse_pip(_read_text(os.path.join(DATA_DIR, "polip", f"{p}.pip.gz")))
        t_m, c_m = parse_pip(_read_text(os.path.join(DATA_DIR, "minlplib", f"{m}.pip")))
        relation = _equivalent_polynomials(t_p, c_p, t_m, c_m)
        same = relation is not None

        page = os.path.join(DATA_DIR, "polip", f"{p}.php")
        pp, pd = _polip_page_values(page) if os.path.exists(page) else listing.get(p, (None, None))
        mp, md = mlib.get(m, (None, None))
        primals = [v for v in (pp, mp if same else None) if v is not None]
        duals = [v for v in (pd, md if same else None) if v is not None]
        best_primal = min(primals) if primals else None
        best_dual = max(duals) if duals else None

        # Parser check: the MINLPLib .sol stores the objective value (objvar) of its point;
        # evaluating that point with our parsed polynomial must reproduce it.
        sol_check = {}
        sm = os.path.join(DATA_DIR, "minlplib", f"{m}.p1.sol")
        if os.path.exists(sm):
            txt = _read_text(sm)
            vals = read_sol(sm)
            x = {k: int(round(vals.get(f"b{k}", vals.get(f"x{k}", 0)))) for k in range(1, n + 1)}
            ours = _terms_to_instance(s, n, t_m, c_m).evaluate(x)
            mo = re.search(r"objvar\s+(\S+)", txt)
            stored = float(mo.group(1)) if mo else None
            sol_check["minlplib_point_obj"] = ours
            sol_check["minlplib_point_ok"] = stored is not None and abs(ours - stored) < 1e-6
        sp = os.path.join(DATA_DIR, "polip", f"{p}.sol.gz")
        if os.path.exists(sp):
            vals = read_sol(sp)
            x = {k + 1: int(round(vals.get(f"x{k}", 0))) for k in range(n)}   # POLIP: x0 -> x#1
            sol_check["polip_point_obj"] = _terms_to_instance(s, n, t_p, c_p).evaluate(x)

        refs[s] = dict(
            n=n, r=r, polip_name=p, minlplib_name=m, same_polynomial=same, relation=relation,
            polip_primal=pp, polip_dual=pd, minlplib_primal=mp, minlplib_dual=md,
            best_primal=best_primal, best_dual=best_dual,
            proven_optimal=(best_primal is not None and best_dual is not None
                            and abs(best_primal - best_dual) <= 1e-6 * max(1.0, abs(best_primal))),
            **sol_check,
        )
        if verbose:
            print(f"  {s:10s} same_poly={same}  primal={best_primal}  dual={best_dual}  {sol_check}")
    with open(os.path.join(DATA_DIR, "references.json"), "w", encoding="utf-8") as fh:
        json.dump(refs, fh, indent=1)
    return refs


def load_references():
    path = os.path.join(DATA_DIR, "references.json")
    if not os.path.exists(path):
        download_all(verbose=False)
        return build_references(verbose=False)
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_instance(n, r, refs=None):
    """Load instance (n, r) from the POLIP file, with merged reference values attached."""
    p = polip_name(n, r)
    path = os.path.join(DATA_DIR, "polip", f"{p}.pip.gz")
    if not os.path.exists(path):
        download_all(verbose=False)
    terms, const = parse_pip(_read_text(path))
    inst = _terms_to_instance(short_name(n, r), n, terms, const)
    refs = refs if refs is not None else load_references()
    inst.ref = refs.get(inst.name, {})
    return inst


if __name__ == "__main__":
    print("Downloading instances ...")
    download_all()
    print("Building references ...")
    build_references()
