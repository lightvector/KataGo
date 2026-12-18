#!/usr/bin/env python3
"""
讓 KataGo 在每一組牆 (walls.cfg 裡的 wallSet_<名稱>) 上自己跟自己下 N 盤，存成 SGF。

為什麼不用 `katago match`：牆只在 gtp 指令裡讀 (cpp/command/gtp.cpp)，
match 指令完全不會放牆。所以這裡改成開 `katago gtp`，用 genmove b / genmove w
輪流下，下完用 printsgf 存檔。

每組牆存在 <輸出資料夾>/<牆名稱>/game_01.sgf ...，已經存在的棋譜會跳過，
所以中途斷掉重跑同一行指令就會接著下。
結果另外記在 <輸出資料夾>/summary.csv（含 komi 欄）。
用 --komis 7.5,5.5,3.5 或 --plan plan.csv 可以掃描貼目，棋譜存在 <牆名稱>/komi_<貼目>/。
用 --workers N 可以同時開 N 個 KataGo。
用 --range 1-150 可以只下其中幾盤，讓兩張卡用同一個 --out 分攤同一組牆。
牆的名稱和位置記在 SGF 根節點的 WS[名稱]、WP[D4,E5,...]（自訂欄位），
改過的 LizzieYzy 載入時會自動換牆。
每一手的黑方勝率、黑方領先目數寫在該手的註解 C[...]，
也另外存成 <牆名稱>/game_01_moves.csv（seconds 欄 = 這一手想了幾秒）。
summary.csv 的 avg_move_seconds = 這一盤平均每手花幾秒（含認輸那一手）。
另外每個節點也寫入 LizzieYzy 的 LZ[...] 分析格式，所以 LizzieYzy 的勝率曲線和候選點會顯示。
"""
import argparse
import csv
import os
import re
import subprocess
import sys
import time


def read_wall_sets(config_path):
    names = []
    with open(config_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.match(r"\s*wallSet_([A-Za-z0-9_]+)\s*=", line)
            if m:
                names.append(m.group(1))
    return names


class Gtp:
    def __init__(self, cmd, stderr_file):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=stderr_file, text=True, bufsize=1)

    def send(self, command):
        self.p.stdin.write(command + "\n")
        self.p.stdin.flush()
        lines = []
        while True:
            line = self.p.stdout.readline()
            if line == "":
                raise RuntimeError("KataGo 意外結束了 (指令: %s)，請看 log 檔" % command)
            line = line.rstrip("\r\n")
            if line == "" and lines:
                break
            if line == "" and not lines:
                continue
            lines.append(line)
        text = "\n".join(lines)
        if text.startswith("?"):
            raise RuntimeError("GTP 錯誤 (指令: %s): %s" % (command, text))
        return text[1:].strip()

    def close(self):
        try:
            self.send("quit")
        except Exception:
            pass
        try:
            self.p.wait(timeout=30)
        except Exception:
            self.p.kill()


def parse_info(text):
    """從 kata-genmove_analyze 的回應拿出 (下的位置, 資訊)。
    資訊 = (黑勝率, 黑領先目數, 這一手總共搜尋的 visits, 最佳點, 最佳點的 visits)，
    勝率/目差/總 visits 取自 rootInfo (整個搜尋樹的根)。"""
    move = ""
    best = ""
    best_visits = None
    root = {}
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("play "):
            move = line[5:].strip()
        elif line.startswith("info "):
            head = line.split(" rootInfo ")[0]
            first = head.split(" info ")[0].split()
            for i in range(len(first) - 1):
                if first[i] == "move" and not best:
                    best = first[i + 1]
                elif first[i] == "visits" and best_visits is None:
                    best_visits = int(first[i + 1])
            if " rootInfo " in line:
                t = line.split(" rootInfo ")[1].split()
                for i in range(len(t) - 1):
                    if t[i] in ("visits", "winrate", "scoreLead") and t[i] not in root:
                        root[t[i]] = t[i + 1]
    if "winrate" not in root:
        return move, None
    return move, (float(root["winrate"]), float(root["scoreLead"]), int(float(root["visits"])),
                  best, best_visits)


def make_lz(text, color):
    """把 kata-genmove_analyze 的結果轉成 LizzieYzy 存分析用的 LZ[...] 內容，
    讓 LizzieYzy 的勝率曲線、候選點能顯示。LizzieYzy 的格式是「輪到誰下」的觀點，
    而我們要 KataGo 回報黑方觀點，所以白方下的那一手要翻轉。"""
    flip = color == "w"
    root = {}
    cands = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("info "):
            continue
        head, _, tail = line.partition(" rootInfo ")
        t = tail.split()
        for i in range(len(t) - 1):
            if t[i] not in root:
                root[t[i]] = t[i + 1]
        for seg in head[len("info "):].split(" info "):
            tok = seg.split()
            d = {}
            pv = []
            i = 0
            while i < len(tok) - 1:
                if tok[i] == "pv":
                    pv = tok[i + 1:]
                    break
                d[tok[i]] = tok[i + 1]
                i += 2
            if "move" not in d or "winrate" not in d:
                continue
            wr = float(d["winrate"])
            lead = float(d.get("scoreLead", d.get("scoreMean", "0")))
            if flip:
                wr, lead = 1 - wr, -lead
            cands.append("move %s visits %d winrate %d prior %d scoreMean %.2f pv %s" % (
                d["move"], int(d.get("visits", "0")), int(round(wr * 10000)),
                int(round(float(d.get("prior", "0")) * 10000)), lead, " ".join(pv or [d["move"]])))
    if not cands or "winrate" not in root:
        return None
    wr = float(root["winrate"])
    lead = float(root.get("scoreLead", "0"))
    if flip:
        wr, lead = 1 - wr, -lead
    line1 = "KataGo %.1f %d %.1f %.1f" % (100 - wr * 100, int(float(root.get("visits", "0"))),
                                       lead, float(root.get("scoreStdev", "0")))
    return line1 + "\n" + " info ".join(cands)


def add_move_comments(sgf, infos, lzs=None):
    """在第 i 個著手節點加上 C[黑勝率 .. 黑領先 ..]。
    第 i 手下之前的分析 (lzs[i]) 是「第 i-1 手之後的局面」，照 LizzieYzy 的習慣放在前一個節點
    (第 1 手之前的不放，因為 LizzieYzy 處理根節點 LZ 會錯位)；認輸那一次的分析放在最後一個節點。"""
    lzs = lzs or []
    out = []
    i = 0
    n = 0
    while i < len(sgf):
        if sgf[i] == ";" and i + 1 < len(sgf) and sgf[i + 1] in "BW" and sgf[i + 2:i + 3] == "[":
            # 根節點不放 LZ：LizzieYzy 看到根節點有 LZ 時，會把之後每個 LZ 都往後挪一手
            if n >= 1 and n < len(lzs) and lzs[n]:
                out.append("LZ[%s]" % lzs[n])
        if sgf[i] == ")" and i == len(sgf.rstrip()) - 1 and n < len(lzs) and lzs[n]:
            out.append("LZ[%s]" % lzs[n])
        out.append(sgf[i])
        if sgf[i] == ";" and i + 1 < len(sgf) and sgf[i + 1] in "BW" and sgf[i + 2:i + 3] == "[":
            j = sgf.index("]", i) + 1
            out.append(sgf[i + 1:j])
            if n < len(infos) and infos[n] is not None:
                wr, lead, visits, best, best_visits = infos[n]
                out.append("C[黑勝率 %.1f%%，黑領先 %.1f 目，總搜尋 %d visits，最佳點 %s（%s visits）]"
                           % (wr * 100, lead, visits, best, best_visits))
            n += 1
            i = j
            continue
        i += 1
    return "".join(out)


def tag_sgf(path, wall_name, wall_points, game_no, result_if_resign, infos=None, lzs=None):
    with open(path, encoding="utf-8") as f:
        sgf = f.read()
    if infos:
        sgf = add_move_comments(sgf, infos, lzs)
    # WS/WP: 牆的名稱和位置，改過的 LizzieYzy 載入棋譜時會自動換成這組牆
    extra = "GN[%s game %d]WS[%s]WP[%s]C[wallSet: %s]" % (
        wall_name, game_no, wall_name, wall_points or "none", wall_name)
    if result_if_resign and "RE[" not in sgf:
        extra += "RE[%s]" % result_if_resign
    # 插在根節點 "(;" 後面
    sgf = sgf.replace("(;", "(;" + extra, 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(sgf)
    m = re.search(r"RE\[([^\]]*)\]", sgf)
    return m.group(1) if m else ""


def play_task(task):
    """跑一組 (牆, 貼目, 盤數)。task = (name, komi, games, wall_dir, args)。"""
    name, komi, games, wall_dir, args = task
    os.makedirs(wall_dir, exist_ok=True)
    tag = "%s komi %g" % (name, komi)
    lo, hi = 1, games
    if args.range:
        lo, hi = (int(x) for x in args.range.split("-"))
        hi = min(hi, games)
    todo = [g for g in range(lo, hi + 1)
            if not os.path.exists(os.path.join(wall_dir, "game_%02d.sgf" % g))]
    if not todo:
        print("[%s] 第 %d-%d 盤已經下完，跳過" % (tag, lo, hi), flush=True)
        return
    summary_path = os.path.join(args.out, "summary.csv")

    override = "useWallSet=%s,defaultBoardSize=%d,reportAnalysisWinratesAs=BLACK,logDir=%s" % (
        name, args.boardsize, os.path.join(wall_dir, "logs"))
    if args.override:
        override += "," + args.override
    cmd = [args.katago, "gtp", "-model", args.model, "-config", args.config,
           "-override-config", override]
    errlog = open(os.path.join(wall_dir, "katago_stderr.log"), "a")
    gtp = Gtp(cmd, errlog)
    try:
        walls_resp = gtp.send("kata-get-walls")
        print("[%s] 牆：%s" % (tag, walls_resp), flush=True)
        parts = walls_resp.split()
        wall_points = parts[2] if len(parts) >= 3 and parts[2] != "none" else ""
        gtp.send("boardsize %d" % args.boardsize)
        gtp.send("komi %g" % komi)
        for g in todo:
            # 另一個行程（例如換卡補跑）可能已經下完這盤，就跳過，避免重複覆蓋
            if os.path.exists(os.path.join(wall_dir, "game_%02d.sgf" % g)):
                print("[%s] 第 %d 盤已經有了，跳過" % (tag, g), flush=True)
                continue
            t0 = time.time()
            gtp.send("clear_board")
            color = "b"
            passes = 0
            moves = 0
            resign_result = ""
            infos = []
            lzs = []
            rows = []
            move_secs = []  # 每一手 genmove 花的秒數（含認輸那一手）
            while moves < args.max_moves:
                # interval 很大 = 只在搜尋結束時回報一次分析
                tm = time.time()
                resp = gtp.send("kata-genmove_analyze %s interval 100000 rootInfo true" % color)
                move_secs.append(time.time() - tm)
                mv, info = parse_info(resp)
                lzs.append(make_lz(resp, color))
                mv = mv.lower()
                moves += 1
                if info is not None:
                    wr, lead, visits, best, best_visits = info
                    rows.append([moves, color.upper(), mv, "%.4f" % wr, "%.2f" % lead,
                                 visits, best.lower(), best_visits, "%.3f" % move_secs[-1]])
                if mv != "resign":
                    infos.append(info)
                if mv == "resign":
                    resign_result = "W+R" if color == "b" else "B+R"
                    break
                passes = passes + 1 if mv == "pass" else 0
                if passes >= 2:
                    break
                color = "w" if color == "b" else "b"
            sgf_path = os.path.abspath(os.path.join(wall_dir, "game_%02d.sgf" % g))
            tmp_path = sgf_path + ".tmp"
            gtp.send("printsgf " + tmp_path)
            result = tag_sgf(tmp_path, name, wall_points, g, resign_result, infos, lzs)
            with open(os.path.join(wall_dir, "game_%02d_moves.csv" % g), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["move", "color", "coord", "black_winrate", "black_scoreLead",
                            "total_visits", "best_move", "best_move_visits", "seconds"])
                w.writerows(rows)
            if not result:
                result = "unfinished(%d moves)" % moves
            os.replace(tmp_path, sgf_path)
            secs = time.time() - t0
            avg_move = sum(move_secs) / len(move_secs) if move_secs else 0.0
            print("[%s] 第 %d/%d 盤：%d 手，結果 %s，用了 %.0f 秒，平均每手 %.2f 秒" %
                  (tag, g, games, moves, result, secs, avg_move), flush=True)
            with SUMMARY_LOCK:
                new_file = not os.path.exists(summary_path)
                with_komi = with_avg = True
                if not new_file:
                    with open(summary_path, encoding="utf-8") as f:
                        header = f.readline()
                    with_komi = "komi" in header
                    with_avg = "avg_move_seconds" in header
                with open(summary_path, "a", newline="") as f:
                    w = csv.writer(f)
                    if new_file:
                        w.writerow(["wallSet", "game", "moves", "result", "seconds", "komi",
                                    "avg_move_seconds"])
                    row = [name, g, moves, result, "%.0f" % secs]
                    if with_komi:
                        row.append("%g" % komi)
                        if with_avg:
                            row.append("%.3f" % avg_move)
                    w.writerow(row)
    finally:
        gtp.close()
        errlog.close()


SUMMARY_LOCK = None


def _init_worker(lock):
    global SUMMARY_LOCK
    SUMMARY_LOCK = lock


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--katago", default="./katago")
    ap.add_argument("--model", default="model.bin.gz")
    ap.add_argument("--config", default="walls.cfg")
    ap.add_argument("--out", default="wall_games")
    ap.add_argument("--games", type=int, default=10, help="每組牆（每個貼目）下幾盤")
    ap.add_argument("--sets", default="", help="用逗號分開的牆名稱；不給就跑 config 裡全部的 wallSet_；none 表示空白棋盤（無牆）")
    ap.add_argument("--boardsize", type=int, default=19)
    ap.add_argument("--komi", type=float, default=7.5)
    ap.add_argument("--komis", default="",
                    help="貼目掃描，用逗號分開，例如 7.5,5.5,3.5；每組牆每個貼目各下 --games 盤，"
                         "存在 <out>/<牆>/komi_<貼目>/")
    ap.add_argument("--plan", default="",
                    help="CSV 檔，欄位 wallSet,komi,games，每列指定一組牆用哪個貼目下幾盤（會蓋過 --sets/--komis/--games）")
    ap.add_argument("--workers", type=int, default=1, help="同時開幾個 KataGo 一起下（共用同一張 GPU）")
    ap.add_argument("--range", default="",
                    help="只下第 a 到 b 盤，例如 1-150；讓兩張卡（兩個指令）分攤同一組牆的盤數，用同一個 --out")
    ap.add_argument("--max-moves", type=int, default=600, help="超過這麼多手就停 (避免無限下)")
    ap.add_argument("--override", default="", help="額外的 -override-config，例如 maxVisits=500,numSearchThreads=6")
    args = ap.parse_args()

    all_names = read_wall_sets(args.config)
    sweep = bool(args.komis or args.plan)
    plan = []  # (name, komi, games)
    if args.plan:
        with open(args.plan, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                plan.append((r["wallSet"].strip(), float(r["komi"]), int(r["games"])))
    else:
        names = [s.strip() for s in args.sets.split(",") if s.strip()] if args.sets else all_names
        komis = [float(k) for k in args.komis.split(",") if k.strip()] if args.komis else [args.komi]
        plan = [(n, k, args.games) for n in names for k in komis]
    bad = sorted({n for n, _, _ in plan if n != "none" and n not in set(all_names)})  # none = 空白棋盤（無牆）
    if bad:
        sys.exit("config 裡找不到這些牆：%s" % ", ".join(bad))
    print("要跑 %d 組 (牆, 貼目)，共 %d 盤" % (len(plan), sum(g for _, _, g in plan)), flush=True)

    os.makedirs(args.out, exist_ok=True)
    tasks = []
    for name, komi, games in plan:
        wall_dir = os.path.join(args.out, name)
        if sweep:
            wall_dir = os.path.join(wall_dir, "komi_%g" % komi)
        tasks.append((name, komi, games, wall_dir, args))

    import multiprocessing as mp
    lock = mp.Lock()
    if args.workers <= 1:
        _init_worker(lock)
        for t in tasks:
            play_task(t)
    else:
        with mp.Pool(args.workers, initializer=_init_worker, initargs=(lock,)) as pool:
            for _ in pool.imap_unordered(play_task, tasks):
                pass
    print("全部完成，棋譜在 %s/" % args.out, flush=True)


if __name__ == "__main__":
    main()
