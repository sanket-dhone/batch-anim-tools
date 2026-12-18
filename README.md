# Batch Animation Tools

Ease curves, motion presets, retiming, loops, stagger and spin for many selected objects at once.

```
Batch Animation Tools - ease, preset, retime, loop, offset and spin the
animation of many objects at once.

View3D > Sidebar > Anim Tools (Make Cyclic / Remove Cycles also sit in
Object > Animation).
  Ease     Flow-style ease curves (cubic Bezier, like CSS) with a preset
           gallery, a live preview, two handle sliders and saved presets.
           Edit Curve opens a larger editor beside the sidebar whose handles
           are dragged with the mouse (Live: the keys follow while dragging).
           Applied as real Bezier handles to selected keys, all keys, or
           the segment under the playhead.
  Motion   One-click presets from the current pose at the playhead: slide,
           pop, turn, drop & bounce, appear/disappear, shake, swing, pulse.
           Staggered across the selection. Slide/pop/drop/shake/pulse key
           the Delta transforms, so the object can still be moved.
  Timing   Insert or remove time at the playhead, retime to a length or
           speed, nudge keys by a frame, snap keys to whole frames.
  Loop     Cycles modifiers on every F-curve of the selected objects. All
           curves can be given one loop length so they stay in sync, and
           loops whose last key differs from the first can be closed.
  Offset   Shift each selected object's keys, staggered by name, position,
           distance from the active object, or in random order.
  Spin     Endless rotation about an object's own axis at a set RPM, or a
           whole number of turns over the scene range (seamless loops).
  Utility  Select every animated object; set the scene range to the keys.
```

**Where:** View3D > Sidebar > Anim Tools, Object > Animation

## Requirements

Blender 4.4 or newer.

## Install

1. Open `batch_anim_tools.py` above and click **Download raw file**.
2. In Blender: **Edit > Preferences > Add-ons**, open the drop-down at the top right,
   choose **Install from Disk...**, pick `batch_anim_tools.py` and tick the add-on to enable it.

## License

GPL-3.0-or-later, see [LICENSE](LICENSE).

Made by Sanket Dhone, developed with Claude Code.
