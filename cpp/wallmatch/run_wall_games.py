#!/usr/bin/env python3
"""
讓 KataGo 在每一組牆 (walls.cfg 裡的 wallSet_<名稱>) 上自己跟自己下 N 盤，存成 SGF。

為什麼不用 `katago match`：牆只在 gtp 指令裡讀 (cpp/command/gtp.cpp)，
match 指令完全不會放牆。所以這裡改成開 `katago gtp`，用 genmove b / genmove w
輪流下，下完用 printsgf 存檔。

每組牆存在 <輸出資料夾>/<牆名稱>/game_01.sgf ...，已經存在的棋譜會跳過，
所以中途斷掉重跑同一行指令就會接著下。
結果另外記在 <輸出資料夾>/summary.csv。
牆的名稱和位置記在 SGF 根節點的 WS[名稱]、WP[D4,E5,...]（自訂欄位），
改過的 LizzieYzy 載入時會自動換牆。
每一手的黑方勝率、黑方領先目數寫在該手的註解 C[...]，
也另外存成 <牆名稱>/game_01_moves.csv。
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


def add_move_comments(sgf, infos):
    """在第 i 個著手節點加上 C[黑勝率 .. 黑領先 ..]。"""
    out = []
    i = 0
    n = 0
    while i < len(sgf):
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


def tag_sgf(path, wall_name, wall_points, game_no, result_if_resign, infos=None):
    with open(path, encoding="utf-8") as f:
        sgf = f.read()
    if infos:
        sgf = add_move_comments(sgf, infos)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--katago", default="./katago")
    ap.add_argument("--model", default="model.bin.gz")
    ap.add_argument("--config", default="walls.cfg")
    ap.add_argument("--out", default="wall_games")
    ap.add_argument("--games", type=int, default=10, help="每組牆下幾盤")
    ap.add_argument("--sets", default="", help="用逗號分開的牆名稱；不給就跑 config 裡全部的 wallSet_")
    ap.add_argument("--boardsize", type=int, default=19)
    ap.add_argument("--komi", type=float, default=7.5)
    ap.add_argument("--max-moves", type=int, default=600, help="超過這麼多手就停 (避免無限下)")
    ap.add_argument("--override", default="", help="額外的 -override-config，例如 maxVisits=500,numSearchThreads=6")
    args = ap.parse_args()

    names = [s.strip() for s in args.sets.split(",") if s.strip()] if args.sets else read_wall_sets(args.config)
    all_names = set(read_wall_sets(args.config))
    bad = [n for n in names if n not in all_names]
    if bad:
        sys.exit("config 裡找不到這些牆：%s" % ", ".join(bad))
    print("要跑的牆 (%d 組)：%s" % (len(names), ", ".join(names)), flush=True)

    os.makedirs(args.out, exist_ok=True)
    summary_path = os.path.join(args.out, "summary.csv")
    new_summary = not os.path.exists(summary_path)

    for name in names:
        wall_dir = os.path.join(args.out, name)
        os.makedirs(wall_dir, exist_ok=True)
        todo = [g for g in range(1, args.games + 1)
                if not os.path.exists(os.path.join(wall_dir, "game_%02d.sgf" % g))]
        if not todo:
            print("[%s] 已經下完 %d 盤，跳過" % (name, args.games), flush=True)
            continue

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
            print("[%s] 牆：%s" % (name, walls_resp), flush=True)
            parts = walls_resp.split()
            wall_points = parts[2] if len(parts) >= 3 and parts[2] != "none" else ""
            gtp.send("boardsize %d" % args.boardsize)
            gtp.send("komi %g" % args.komi)
            for g in todo:
                t0 = time.time()
                gtp.send("clear_board")
                color = "b"
                passes = 0
                moves = 0
                resign_result = ""
                infos = []
                rows = []
                while moves < args.max_moves:
                    # interval 很大 = 只在搜尋結束時回報一次分析
                    resp = gtp.send("kata-genmove_analyze %s interval 100000 rootInfo true" % color)
                    mv, info = parse_info(resp)
                    mv = mv.lower()
                    moves += 1
                    if info is not None:
                        wr, lead, visits, best, best_visits = info
                        rows.append([moves, color.upper(), mv, "%.4f" % wr, "%.2f" % lead,
                                     visits, best.lower(), best_visits])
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
                result = tag_sgf(tmp_path, name, wall_points, g, resign_result, infos)
                with open(os.path.join(wall_dir, "game_%02d_moves.csv" % g), "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["move", "color", "coord", "black_winrate", "black_scoreLead",
                                "total_visits", "best_move", "best_move_visits"])
                    w.writerows(rows)
                if not result:
                    result = "unfinished(%d moves)" % moves
                os.replace(tmp_path, sgf_path)
                secs = time.time() - t0
                print("[%s] 第 %d/%d 盤：%d 手，結果 %s，用了 %.0f 秒" %
                      (name, g, args.games, moves, result, secs), flush=True)
                with open(summary_path, "a", newline="") as f:
                    w = csv.writer(f)
                    if new_summary:
                        w.writerow(["wallSet", "game", "moves", "result", "seconds"])
                        new_summary = False
                    w.writerow([name, g, moves, result, "%.0f" % secs])
        finally:
            gtp.close()
            errlog.close()
    print("全部完成，棋譜在 %s/" % args.out, flush=True)


if __name__ == "__main__":
    main()
