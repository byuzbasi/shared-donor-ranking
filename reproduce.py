"""Audit the released evidence and reconstruct the four tables and three plot inputs."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import shutil
import sys
import tempfile
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from math import factorial, isclose, isqrt
from pathlib import Path

if not __debug__:
    raise RuntimeError("Assertions are required. Disable Python optimization.")
sys.dont_write_bytecode = True
Rat = F
root = Path(__file__).resolve().parent
data = root / "data"
grid = 2**128


def table(path):
    with path.open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src, delimiter="\t"))


def save(path, header, lines):
    with path.open("x", encoding="utf-8", newline="") as stream:
        out = csv.writer(stream, delimiter="\t", lineterminator="\n")
        out.writerow(header.split())
        out.writerows(lines)


def key(r):
    return r["arch"], *(int(r[t]) for t in ("slot", "index", "i", "j"))


def integrity():
    entries = table(root / "manifest.tsv")
    files = {r["relative_path"] for r in entries}
    assert len(entries) == len(files)
    for row in entries:
        path = root / row["relative_path"]
        assert root in path.resolve().parents and not path.is_symlink()
        buf = path.read_bytes()
        if len(buf) != int(row["bytes"]) or hashlib.sha256(buf).hexdigest() != row["sha256"]:
            raise ValueError("File integrity check failed for " + row["relative_path"])
    required = {"reproduce.py", "gelu.py", "silu.py", "reserve.py",
                "figures/charts.tex", "figures/artwork.tex",
                "data/durations.json", "data/evidence.json.gz", "data/panel.tsv", "data/history.tsv",
                "data/protocol.json", "data/centres.tsv", "data/sessions.tsv"}
    assert required <= files
    return {f[9:] for f in files if f.startswith("expected/")}


def fraction(x):
    return F(int(x[0], 16), int(x[1], 16)) if isinstance(x, list) else F(x)


def bracket(x):
    a = isqrt(x.numerator * grid**2 // x.denominator)
    return [a, a + int(a*a < x * grid**2)]


def check_constants():
    u, gamma = F(1, 2**53), F(1, 2**38)
    t = 2 * 8192 * u
    assert t/(1-t) < gamma
    assert (1-gamma)*(1-u)**12*(1+F(1, 2**30)) > 1
    for z, n in [(F(1, 2), 14), (F(5, 8), 18)]:
        assert z**(n+1) / (factorial(n+1)*(1-z/(n+2))) < F(1, 2**54)
    beta = F(7, 8)
    assert 2/(1+beta**2) == F(128, 113)
    assert F("1.06425")**2 < F(128, 113) < F("1.06435")**2

def verify_case(arch, bits, unit, pkt, stages_out, rays_out, contrasts, count, protocol):
    row = unit["row"]
    key = (arch, int(unit["index"]), *row["pair"])
    stages = pkt["lower"]
    spec = protocol[arch]
    nstages = len(spec["stages"])
    assert [x["stage"] for x in stages] == spec["stages"]
    assert (stages[nstages//2]["stage"], stages[-1]["stage"]) == (spec["control"], spec["final"])
    assert bits == (80 if arch == "gpt2" else 57)
    assert 2 * spec["width"] == spec["frame_dim"]
    margin = min(F(t)*row["sign"] for t in row["G"])
    assert margin > 0
    count["pairs"] += 1
    stages = pkt["lower"]
    assert len(stages) == nstages
    for e in stages:
        assert e["pass"] and not e["next_pass"] and e["next_tick"] == e["tick"] + 1
        assert F(e["mu"]) == margin and 0 <= fraction(e["loss"]) < margin <= fraction(e["next"])
        if arch == "olmicro":
            assert 0 < F(e["exact"]) < margin
        count["stages"] += 1
    ticks = [e["tick"] for e in stages]
    assert ticks == sorted(ticks)
    w = pkt["witness"]
    ev = w["evidence"]
    orientation = row["sign"] if arch == "gpt2" else 1
    upper = {"identity": grid}
    assert set(ev["rays"]) == {"gradient", "tangent"}
    for name, ray in ev["rays"].items():
        points = {}
        for obs in ray["probes"]:
            x, y, z, v = obs["arms"]
            assert x <= y and z <= v
            assert obs["gap"] == ([x-v, y-z] if orientation == 1 else [z-y, v-x])
            points[obs["tick"]] = obs["gap"]
            count["probes"] += 1
        i, j = ray["positive_tick"], ray["negative_tick"]
        assert points[i][0] > 0 > points[j][1] and points[j] == ray["gap"]
        assert 0 < i < j and ray["status"] == "reversal" and ray["delta_bits"] == 54
        assert [j*d for d in ray["d"]] == ray["delta_numerator"]
        # The common projection grid cancels between the two squared norms.
        step2 = F(sum(ray["squares"]), sum(ev["ref"])) * 2**(2*(bits-54))
        assert ray["inner"] == bracket(step2*i*i)
        assert ray["outer"] == bracket(step2*j*j)
        upper[name] = ray["outer"][1]
        count["rays"] += 1
    assert upper == w["upper"]["verified"]
    assert w["upper"]["tick"] == min(upper.values())
    assert 0 < ticks[0] <= ticks[nstages//2] < ticks[-1] < min(upper.values()) < grid
    if key == ("gpt2", 8620, 0, 2):
        assert margin == F(440996680934481, 2**52)
        assert ticks[-1] == 180539705810558116863540079400959804883
        slack = margin - fraction(stages[-1]["loss"])
        assert F("3.39e-41") < slack < F("3.40e-41")
        assert fraction(stages[-1]["next"]) - margin > F("7.01e-40")
        tangent = ev["rays"]["tangent"]
        assert upper["tangent"] == min(upper.values())
        assert tangent["negative_tick"] == 40484147 and tangent["gap"][1] == -1553682324033054
        assert ticks[nstages//2] < grid//2 <= ticks[-1]
    for e in stages:
        stages_out.append([*key, e["stage"], e["tick"], e["next_tick"],
                           e["mu"], e["pass"], e["next_pass"]])
    for name, ray in ev["rays"].items():
        assert len(ray["probes"]) == 2 and len(ray["d"]) == spec["frame_dim"]
        rays_out.append([*key, name, ray["positive_tick"], ray["negative_tick"],
                         *ray["gap"], *ray["outer"]])
    if arch == "gpt2":
        e = stages[-1]
        def bound(k, direction):
            # Widen each saved binary64 term before adding as exact rationals.
            def edge(x):
                return max(F(0), F(math.nextafter(x, direction)))
            return sum(map(edge, e["shares"][:4])) + min(map(edge, e["candidates"][:k]))
        ratio = fraction(e["loss"]) / F(e["mu"])
        lo3, lo4, lo5 = [bound(k, -math.inf) for k in [3, 4, 5]]
        hi5 = bound(5, math.inf)
        assert lo3 >= lo4 > 1 + F("4e-8") and lo5 <= ratio <= hi5 and ratio < 1
        assert e["active"] == "joint"
        contrasts.append([*key, str(lo3), str(lo4), str(lo5), str(hi5), e["active"]])
    u, source = min((v, k) for k, v in upper.items())
    assert w["upper"]["source"] == source
    return ticks[0], ticks[nstages//2], ticks[-1], u, source


def screen(protocol, target):
    panel = table(data/"panel.tsv")
    history = table(data/"history.tsv")
    assert len(panel) == len({r["index"] for r in panel}) == 20
    assert len(history) == len({r["index"] for r in history}) == 34
    assert not {r["index"] for r in panel} & {r["index"] for r in history}
    assert len({p[t] for p in panel for t in ["clean_sha", "donor_sha"]}) == 40
    centres = table(data/"centres.tsv")
    assert len(centres) == 3720
    assert all(F(r[t+"_lo"]) <= F(r[t+"_hi"]) for r in centres for t in ("S","G","D2"))
    selected, screening = {}, []
    for a, spec in protocol.items():
        totals = [0, 0, 0, 0, 0, 0]
        for n, p in enumerate(panel,1):
            assert (int(p['slot']),int(p['template_slot']),p['order'])==(n,(n+1)//2,'IO_S_S' if n%2 else 'S_IO_S')
            group = [r for r in centres if key(r)[:3]==(a,n,int(p['index']))]
            assert sorted(key(r)[3:] for r in group)==list(combinations(range(spec['heads']),2))
            valid = []
            for r in group:
                assert Rat(r['D2_lo'])>0
                signs = [int(Rat(r[t+'_lo'])>0)-int(Rat(r[t+'_hi'])<0) for t in ['S','G']]
                if signs[0] and signs[0]==signs[1]:
                    assert r['status']=='aligned' and int(r['sign'])==signs[0]
                    valid.append(key(r))
                else:
                    assert key(r)==('gpt2',9,8620,5,8) and signs==[0,-1] and r['status']=='unresolved_sign'
            chosen = sorted(valid)[:3] if a=='gpt2' else [k for k in valid if k[3:]==(7,11)]
            assert chosen==sorted(key(r) for r in group if r['selected']=='1')
            counts = [len(group), len(valid), len(group)-len(valid), len(chosen)]
            counts += [sum(int(r["sign"]) == sign for r in group if key(r) in chosen)
                       for sign in (1, -1)]
            totals = [a+b for a, b in zip(totals, counts)]
            selected.update({key(r): r for r in group if key(r) in chosen})
        screening.append(["GPT-2 Small" if a == "gpt2" else "Olmicro", *totals])
    assert screening == [["GPT-2 Small", 1320, 1319, 1, 60, 48, 12],
                         ["Olmicro", 2400, 2400, 0, 20, 20, 0]]
    save(target/"table_1.tsv", "model screened eligible unresolved selected positive negative", screening)
    return selected


def outward(t, up=False, digits=12):
    scale=10**digits
    val=(t*scale+(grid-1 if up else 0))//grid
    return f'{val//scale}.{val%scale:0{digits}d}'

def rounded(x, digits=4):
    factor=10**digits
    y=round(x*factor)
    return f'{y//factor}.{y%factor:0{digits}d}'

def build(target):
    from gelu import prove
    from silu import proof
    cfg = json.loads((data/"protocol.json").read_text(encoding="utf8"))
    assert cfg["grid_bits"] == 128 and F(cfg["restoration"]) == F(1,8)
    assert prove(cfg)["intervals"] == 777 and proof(cfg["silu_proof"])["cells"] == 768
    check_constants()
    protocol = cfg["architectures"]
    selected = screen(protocol, target)
    with gzip.open(data/"evidence.json.gz", "rt", encoding="utf8") as f:
        packets = json.load(f)
    assert len(packets) == 80
    rows, points, examples = [], [], []
    stages, rays, contrasts, count = [], [], [], Counter()
    for rec in packets:
        a, unit, pkt = rec["arch"], rec["unit"], rec["packet"]
        n, index = int(unit["slot"]), int(unit["index"])
        i, j = unit["row"]["pair"]
        centre = selected.pop((a,n,index,i,j))
        sign = unit["row"]["sign"]
        assert int(centre["sign"]) == sign
        for field in ("S", "G", "D2"):
            assert list(map(F, unit["row"][field])) == [F(centre[field+s]) for s in ("_lo", "_hi")]
        b,s,f,u,source = verify_case(a, protocol[a]["reference_bits"], unit, pkt,
                                      stages, rays, contrasts, count, protocol)
        r = dict(arch=a, slot=str(n), index=index, i=i, j=str(j), sign=sign, base_tick=b,
                 separate_tick=s, final_tick=f, upper_tick=u, grid=grid, upper_source=source,
                 wall_s=rec["cost"]["wall_s"], cpu_s=rec["cost"]["cpu_s"])
        gb,gs=Rat(100*(f-b),b),Rat(100*(f-s),s)
        metrics=[gb,gs,Rat(u,b),Rat(u,s),Rat(u,f)]
        line=dict(r)
        line.update(zip(('L_baseline','L_separate','L_joint','U'),[outward(t,t==u) for t in [b,s,f,u]]))
        line.update(zip(('gain_baseline_pct','gain_separate_pct','gap_baseline','gap_separate','gap_joint'),
                        [rounded(m,10) for m in metrics]))
        rows.append(line)
        if (index,j) in {(8620,2),(1481,2),(609,11),(9456,11)}:
            examples.append([str(index),f'$({i},{j})$']+[outward(t,t==u,6) for t in (b,s,f,u)]
                            +[rounded(v) for v in metrics[2:]])
        coords=[rounded(40*(Rat(t,u)-Rat(3,10))/Rat(7,10),5) for t in (b,s,f)]
        assert min(map(float,coords))>=0
        points.append(r'\IntervalMark'+''.join('{'+v+'}' for v in
                      [str(j),str(n),str(index),*coords,rounded(gs),rounded(Rat(u,f))]))
    assert not selected and count == dict(pairs=80, stages=360, rays=160, probes=320)
    assert len(contrasts) == 60
    wins = Counter((x["arch"],x["upper_source"]) for x in rows)
    assert wins == {("gpt2","tangent"):58, ("olmicro","tangent"):20, ("gpt2","gradient"):2}
    assert [(x["index"],x["j"]) for x in rows if x["arch"]=="olmicro" and int(x["slot"])>=18] == [
        (9994,"11"), (1481,"11"), (9456,"11")]
    save(target/"stages.tsv", "arch index i j stage tick next_tick margin pass next_pass", stages)
    save(target/"rays.tsv", "arch index i j ray positive_tick negative_tick gap_lo gap_hi outer_lo outer_hi", rays)
    save(target/"same_point.tsv", "arch index i j lower_3 lower_4 lower_5 upper_5 active", contrasts)
    sessions = table(data/"sessions.tsv")
    assert [(x["arch"],x["phase"]) for x in sessions if x["status"] != "0"] == [("olmicro","pairs")]
    assert len(sessions) == 7
    times = json.loads((data/"durations.json").read_bytes())
    elapsed = times["original_s"] + times["continuation_s"]
    assert elapsed == times["elapsed_to_last_signature_s"] and round(elapsed,2)==2744.10
    assert round(times["max_child_rss_bytes"]/2**30,2) == 5.21
    assert isclose(sum(float(x["wall_s"]) for x in sessions), times["worker_wall_s"])
    assert isclose(sum(float(x["cpu_s"]) for x in sessions), times["worker_cpu_s"])
    assert round(times["worker_cpu_s"],2)==2713.19
    gains, times, clocks=[],[],[]
    for a,label in [('gpt2','GPT-2'),('olmicro','Olmicro')]:
        rr=[x for x in rows if x['arch']==a]
        z=[x for x in sessions if x['arch']==a]
        def span(name):
            values=[Rat(r[name]) for r in rr]
            return rounded(min(values))+r'\,--\,'+rounded(max(values))
        gains.append([label,f'{len(rr)}/{len(rr)}',span('gain_baseline_pct'),span('gain_separate_pct'),span('gap_joint')])
        phase=[sum(float(x['wall_s']) for x in z if x['phase'] in names)
               for names in [('capture',),('centres',),('pairs','completion')]]
        seconds=sum(phase)
        cpu=sum(float(x['cpu_s']) for x in z)
        times.append([label]+[f'{s:,.2f}' for s in [*phase,seconds,cpu]])
        for x in rr:
            wall=float(x['wall_s'])
            assert 12<=wall<=20 if a=='gpt2' else 70<=wall<=100
            clocks.append(r'\TimeMark{'+x['j']+'}{'+x['slot']+'}{'+f'{wall:.5f}'+'}')
    with (target/'cases.tsv').open('x',encoding='utf8',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    with (target/'panel.tex').open('x',encoding='utf8',newline='\n') as out:
        print('% Generated from the 80 archived comparisons. Coordinates use the common 0.30 to 1.00 scale.',file=out)
        for name,series in [('GainRows',gains),('ExampleRows',examples),('TimingRows',times)]:
            print('\\newcommand{\\'+name+'}{%',file=out)
            for line in series:
                print(' & '.join(line)+r'\\',file=out)
            print('}',file=out)
        for name,series in [('PlotRadii',points),('PlotTimes',clocks)]:
            print('\\newcommand{\\'+name+'}{%',file=out)
            print('%\n'.join(series)+'%',file=out)
            print('}',file=out)
    save(target/"table_2.tsv", "model improved gain_baseline_pct gain_separate_pct U_over_L_joint",
         [[s.replace(r"\,--\,", " to ") for s in row] for row in gains])
    save(target/"table_3.tsv", "index pair L_baseline L_separate L_joint U gap_baseline gap_separate gap_joint",
         [[s.strip("$") for s in row] for row in examples])
    save(target/"table_4.tsv", "model capture_s centres_s pairs_s total_s cpu_s",
         [[s.replace(",", "") for s in row] for row in times])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Verify in temporary storage")
    group.add_argument("--output", type=Path, help="Create a new directory with the replay")
    args = parser.parse_args()
    if args.output is not None:
        if args.output.exists() or args.output.is_symlink():
            parser.error("The output directory must be new.")
        if any(p.resolve() in args.output.resolve().parents for p in (root/"expected", data, root/"figures")):
            parser.error("Keep outputs outside the input directories.")
    reference = integrity()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        build(folder)
        assert len(reference) == 9 and reference == {f.name for f in folder.iterdir()}
        for name in sorted(reference):
            assert (root/"expected"/name).read_bytes() == (folder/name).read_bytes(), name
        if args.output is not None:
            for name in ("charts.tex", "artwork.tex"):
                shutil.copyfile(root/"figures"/name, folder/name)
            shutil.copytree(folder, args.output, copy_function=shutil.copyfile)
    print("Verified 3,720 centres, 80 pairs, 360 stages, 160 rays and 320 probes.")
    print("All nine outputs match, including the four tables and three figures' plot inputs.")


if __name__ == "__main__":
    main()

