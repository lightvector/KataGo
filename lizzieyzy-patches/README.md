# LizzieYzy patch for the walls version of KataGo

`lizzieyzy-all.patch` applies to https://github.com/yzyray/lizzieyzy and contains all GUI changes:

- Draw walls as gray blocks; walls are not playable and not liberties
- "KataGo 數地" menu item (kata-final-area)
- Ask the engine for its walls on startup (kata-get-walls) and redraw when they change
- Game menu > 切換牆配置: pick a wallSet_ from walls.cfg or type custom points
- Loading an SGF with WP[points] (and WS[name]) in the root switches Lizzie and the engine to those walls; saved SGFs get WS/WP
  (kata-list-wallsets / kata-set-wallset / kata-set-walls)

Build:

```
git clone https://github.com/yzyray/lizzieyzy.git
cd lizzieyzy
git apply --ignore-whitespace ../lizzieyzy-all.patch
mvn -DskipTests package
```
The result is `target/lizzie-yzy2.5.3-shaded.jar`.
