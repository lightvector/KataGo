#!/usr/bin/env python3
"""
幫舊棋譜補上牆的欄位 WS[名稱] WP[位置]，讓改過的 LizzieYzy 載入時自動換牆。
用法：python3 wallmatch/tag_walls.py wall_games
會看每個子資料夾的名稱 (= 牆的名稱)，到 walls.cfg 找 wallSet_<名稱> 的位置。
已經有 WP[ 的棋譜會跳過。
"""
import os
import re
import sys


def read_wall_sets(config_path):
    sets = {}
    with open(config_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.match(r"\s*wallSet_([A-Za-z0-9_]+)\s*=\s*(.*)", line)
            if m:
                pts = [p.strip() for p in re.split(r"[,\s]+", m.group(2).split("#")[0]) if p.strip()]
                sets[m.group(1)] = ",".join(pts)
    return sets


def main():
    if len(sys.argv) < 2:
        sys.exit("用法：python3 wallmatch/tag_walls.py <棋譜資料夾> [walls.cfg]")
    root = sys.argv[1]
    cfg = sys.argv[2] if len(sys.argv) >= 3 else "walls.cfg"
    sets = read_wall_sets(cfg)
    done = skipped = 0
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            continue
        if name not in sets:
            print("跳過資料夾 %s（walls.cfg 沒有 wallSet_%s）" % (name, name))
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".sgf"):
                continue
            path = os.path.join(d, fn)
            with open(path, encoding="utf-8") as f:
                sgf = f.read()
            if "WP[" in sgf.split(";")[1] if sgf.count(";") >= 1 else False:
                skipped += 1
                continue
            sgf = sgf.replace("(;", "(;WS[%s]WP[%s]" % (name, sets[name] or "none"), 1)
            with open(path, "w", encoding="utf-8") as f:
                f.write(sgf)
            done += 1
    print("補上 %d 個棋譜，%d 個本來就有" % (done, skipped))


if __name__ == "__main__":
    main()
