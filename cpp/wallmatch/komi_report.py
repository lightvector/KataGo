#!/usr/bin/env python3
"""
讀 run_wall_games.py --komis/--plan 產生的 summary.csv，統計每組牆每個貼目的黑勝率，
估出黑勝率 50% 的貼目，並產生下一輪要補下的 plan 檔。

用法：
  python3 komi_report.py <輸出資料夾> [--extra 40]
會寫出 <輸出資料夾>/komi_report.csv 和 <輸出資料夾>/plan_next.csv。

估法：每組牆用 logistic 回歸 P(黑勝) = 1 / (1 + exp(-(a + b*komi)))，
50% 的貼目 = -a/b。Tromp-Taylor 數子時貼目每差 2 才一定會改變勝負，
所以 plan_next 會在估計值兩側各挑一個相差 2 的 .5 貼目補下。
"""
import argparse
import collections
import csv
import math
import os


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def logistic_fit(points):
    """points = [(komi, bwin 0/1)]，用 Newton 法求 a, b（加一點 L2 避免全勝/全敗時發散）。"""
    a, b = 0.0, 0.0
    lam = 0.01
    for _ in range(100):
        ga = gb = 0.0
        haa = hab = hbb = lam
        for x, y in points:
            p = 1 / (1 + math.exp(-(a + b * x)))
            ga += y - p
            gb += (y - p) * x
            w = p * (1 - p)
            haa += w
            hab += w * x
            hbb += w * x * x
        ga -= lam * a
        gb -= lam * b
        det = haa * hbb - hab * hab
        if det <= 1e-12:
            break
        da = (hbb * ga - hab * gb) / det
        db = (haa * gb - hab * ga) / det
        a += da
        b += db
        if abs(da) + abs(db) < 1e-9:
            break
    return a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--extra", type=int, default=40, help="plan_next 每個貼目再多下幾盤")
    args = ap.parse_args()

    data = collections.defaultdict(list)  # name -> [(komi, bwin)]
    with open(os.path.join(args.out, "summary.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            res = r["result"]
            if not res or res[0] not in "BW":
                continue
            data[r["wallSet"]].append((float(r.get("komi") or 7.5), 1 if res[0] == "B" else 0))

    rows = []
    plan = []
    print("%-20s %6s %5s %5s %7s %15s" % ("牆", "貼目", "盤數", "黑勝", "黑勝率", "95% 信賴區間"))
    for name in sorted(data):
        pts = data[name]
        by_k = collections.defaultdict(list)
        for k, y in pts:
            by_k[k].append(y)
        for k in sorted(by_k):
            ys = by_k[k]
            n, bw = len(ys), sum(ys)
            lo, hi = wilson(bw, n)
            print("%-20s %6g %5d %5d %6.1f%% %6.1f%% ~ %5.1f%%" % (name, k, n, bw, 100 * bw / n, 100 * lo, 100 * hi))
            rows.append([name, k, n, bw, round(bw / n, 3), round(lo, 3), round(hi, 3), ""])
        est = ""
        if len(by_k) >= 2:
            a, b = logistic_fit(pts)
            if b < 0:  # 貼目越高黑越難贏，b 應該是負的
                est = round(-a / b, 2)
        print("%-20s 估計黑勝率 50%% 的貼目：%s" % (name, est if est != "" else "無法估計（需要至少兩個貼目且趨勢正確）"))
        rows.append([name, "fit", len(pts), sum(y for _, y in pts), "", "", "", est])
        if est != "":
            lo_k = math.floor((est - 0.5) / 2) * 2 + 0.5
            # 讓兩個候選貼目的差 = 2，且夾住估計值
            for k in (lo_k, lo_k + 2):
                have = len(by_k.get(k, []))
                # run_wall_games 的 games 是「這個貼目總共要幾盤」，已下過的會跳過
                plan.append([name, k, have + args.extra])

    with open(os.path.join(args.out, "komi_report.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["wallSet", "komi", "games", "B_wins", "B_winrate", "ci95_low", "ci95_high", "komi_at_50pct"])
        w.writerows(rows)
    with open(os.path.join(args.out, "plan_next.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["wallSet", "komi", "games"])
        w.writerows(plan)
    print("\n已寫出 komi_report.csv 和 plan_next.csv（下一輪：每組牆在估計值兩側各下 %d 盤）" % args.extra)


if __name__ == "__main__":
    main()
