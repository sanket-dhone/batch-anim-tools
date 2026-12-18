# SPDX-License-Identifier: GPL-2.0-or-later
"""Batch Animation Tools - ease, preset, retime, loop, offset and spin the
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
"""

bl_info = {
    "name": "Batch Animation Tools",
    "author": "Sanket Dhone",
    "version": (1, 2, 0),
    "blender": (4, 4, 0),
    "location": "View3D > Sidebar > Anim Tools, Object > Animation",
    "description": "Ease curves, motion presets, retiming, loops, stagger and "
                   "spin for many selected objects at once",
    "category": "Animation",
}

import json
import math
import os
import random
import re
import time

import blf
import bpy
import bpy.utils.previews
import gpu
from gpu_extras.batch import batch_for_shader
from bpy.props import (BoolProperty, EnumProperty, FloatProperty,
                       FloatVectorProperty, IntProperty, PointerProperty,
                       StringProperty)
from bpy.types import Operator, Panel, PropertyGroup
from mathutils import Matrix, Quaternion, Vector

CYCLE_MODES = (
    ('REPEAT', "Repeat", "Play the keys again and again"),
    ('REPEAT_OFFSET', "Repeat with Offset",
     "Each repeat carries on from the last value (endless travel or spin)"),
    ('MIRROR', "Ping-Pong", "Play forward, then backward"),
)
CHANNEL_ITEMS = (
    ('ALL', "All Channels", "Every animated property"),
    ('TRANSFORMS', "Transforms", "Location, rotation and scale"),
    ('LOCATION', "Location", ""),
    ('ROTATION', "Rotation", ""),
    ('SCALE', "Scale", ""),
)
RANGE_ITEMS = (
    ('SELECTION', "All Selected (in sync)",
     "Every curve loops over the first to last key of all selected objects, "
     "so the whole selection repeats together"),
    ('OBJECT', "Per Object",
     "Every curve of an object loops over that object's first to last key"),
    ('CURVE', "Per Curve", "Each curve loops over its own keys (Blender default)"),
    ('SCENE', "Scene Range",
     "Loop length = scene frame range, so a rendered range loops seamlessly"),
)
ORDER_ITEMS = (
    ('NAME', "Name", "Natural name order (Part 2 before Part 10)"),
    ('X', "X Position", "World X, low to high"),
    ('Y', "Y Position", "World Y, low to high"),
    ('Z', "Z Position", "World Z, low to high"),
    ('DISTANCE', "Distance from Active",
     "Nearest to the active object first (3D cursor if none is active)"),
    ('RANDOM', "Random", "Shuffled order"),
)
AXIS_ITEMS = (('0', "X", "Local X axis"), ('1', "Y", "Local Y axis"),
              ('2', "Z", "Local Z axis"))
ROTATION_PATHS = {"rotation_euler", "rotation_quaternion", "rotation_axis_angle"}
CHANNEL_PATHS = {
    'LOCATION': {"location"},
    'ROTATION': ROTATION_PATHS,
    'SCALE': {"scale"},
}
CHANNEL_PATHS['TRANSFORMS'] = set().union(*CHANNEL_PATHS.values())
# Euler order whose first (innermost) rotation is the given axis, so that
# component turns the object about its own axis
AXIS_FIRST_ORDER = ('XYZ', 'YZX', 'ZXY')
EULER_ORDERS = {'XYZ', 'XZY', 'YXZ', 'YZX', 'ZXY', 'ZYX'}
CLOSED_TOL = 1e-5


# ---------------------------------------------------------------------------
# F-curve access (layered actions in 4.4+, legacy actions before)

def channelbag(idb):
    ad = getattr(idb, "animation_data", None)
    if ad is None or ad.action is None:
        return None
    action = ad.action
    if not hasattr(action, "layers"):
        return action
    if ad.action_slot is None:
        return None
    from bpy_extras import anim_utils
    return anim_utils.action_get_channelbag_for_slot(action, ad.action_slot)


def animated_ids(ob, include_data):
    ids = [ob]
    if include_data:
        data = ob.data
        if data is not None:
            ids.append(data)
            keys = getattr(data, "shape_keys", None)
            if keys is not None:
                ids.append(keys)
        for slot in ob.material_slots:
            mat = slot.material
            if mat is not None:
                ids.append(mat)
                if mat.node_tree is not None:
                    ids.append(mat.node_tree)
    return ids


def object_fcurves(ob, channels='ALL', include_data=False):
    """(id, fcurve) pairs of an object, optionally with its data, shape keys
    and materials (only when all channels are wanted)."""
    paths = CHANNEL_PATHS.get(channels)
    out = []
    for idb in animated_ids(ob, include_data and paths is None):
        bag = channelbag(idb)
        if bag is None:
            continue
        for fc in bag.fcurves:
            if paths is None or fc.data_path in paths:
                out.append((idb, fc))
    return out


def unique_curves(objects, channels, include_data, min_keys=1):
    """{object: [fcurve, ...]} with every F-curve listed once, for the first
    object that uses it (linked duplicates share their action)."""
    seen = set()
    per_object = {}
    for ob in objects:
        curves = []
        for _idb, fc in object_fcurves(ob, channels, include_data):
            ptr = fc.as_pointer()
            if ptr in seen or len(fc.keyframe_points) < min_keys:
                continue
            seen.add(ptr)
            curves.append(fc)
        if curves:
            per_object[ob] = curves
    return per_object


def key_range(curves):
    lo = min(fc.keyframe_points[0].co.x for fc in curves)
    hi = max(fc.keyframe_points[-1].co.x for fc in curves)
    return lo, hi


def loop_jump(fc):
    """Value jump where a repeated curve wraps back to its start; 0 for a
    closed loop. Whole turns of an Euler rotation count as closed."""
    pts = fc.keyframe_points
    jump = pts[-1].co.y - pts[0].co.y
    if fc.data_path == "rotation_euler":
        jump = math.remainder(jump, math.tau)
    return jump


def move_key(kp, dx=0.0, dy=0.0):
    kp.co.x += dx
    kp.co.y += dy
    kp.handle_left.x += dx
    kp.handle_left.y += dy
    kp.handle_right.x += dx
    kp.handle_right.y += dy


def pad_to_range(fc, lo, hi):
    """Hold the first/last value out to lo/hi so the curve's loop length is
    hi - lo. Returns False if the curve already reaches past the range."""
    pts = fc.keyframe_points
    fits = True
    if pts[0].co.x > lo + 1e-4:
        kp = pts.insert(lo, pts[0].co.y, options={'FAST'})
        kp.interpolation = 'CONSTANT'
    elif pts[0].co.x < lo - 1e-4:
        fits = False
    if pts[-1].co.x < hi - 1e-4:
        pts[-1].interpolation = 'CONSTANT'  # only drives the new hold segment
        pts.insert(hi, pts[-1].co.y, options={'FAST'})
    elif pts[-1].co.x > hi + 1e-4:
        fits = False
    return fits


def refresh(context):
    scene = context.scene
    scene.frame_set(scene.frame_current, subframe=scene.frame_subframe)


def natural_key(name):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def has_animation(ob):
    ad = ob.animation_data
    return ad is not None and ad.action is not None


# ---------------------------------------------------------------------------
# Loop

class BATCHANIM_OT_make_cyclic(Operator):
    bl_idname = "batchanim.make_cyclic"
    bl_label = "Make Cyclic"
    bl_description = ("Loop the animation of the selected objects: add a Cycles "
                      "modifier to each of their F-curves")
    bl_options = {'REGISTER', 'UNDO'}

    mode: EnumProperty(name="Mode", items=CYCLE_MODES, default='REPEAT')
    loop_range: EnumProperty(name="Loop Length", items=RANGE_ITEMS, default='SELECTION')
    channels: EnumProperty(name="Channels", items=CHANNEL_ITEMS, default='ALL')
    include_data: BoolProperty(
        name="Include Data & Materials", default=False,
        description="Also loop the animation of the objects' data (e.g. camera "
                    "lens), shape keys and materials")

    @classmethod
    def poll(cls, context):
        return bool(context.selected_objects)

    def execute(self, context):
        per_object = unique_curves(context.selected_objects, self.channels,
                                   self.include_data, min_keys=2)
        if not per_object:
            self.report({'WARNING'}, "The selected objects have no animated "
                                     "F-curves with 2 or more keys")
            return {'CANCELLED'}

        scene = context.scene
        all_curves = [fc for curves in per_object.values() for fc in curves]
        if self.loop_range == 'SELECTION':
            ranges = dict.fromkeys(per_object, key_range(all_curves))
        elif self.loop_range == 'SCENE':
            # frame_end + 1 repeats frame_start, so the range plays as a loop
            ranges = dict.fromkeys(per_object, (scene.frame_start, scene.frame_end + 1))
        elif self.loop_range == 'OBJECT':
            ranges = {ob: key_range(curves) for ob, curves in per_object.items()}
        else:
            ranges = {}

        outside = open_loops = endless = 0
        for ob, curves in per_object.items():
            for fc in curves:
                mod = next((m for m in fc.modifiers if m.type == 'CYCLES'), None)
                if mod is not None and mod.mode_after == 'REPEAT_OFFSET':
                    # already endless (e.g. a Spin); padding would add pauses
                    endless += 1
                    continue
                if ob in ranges and not pad_to_range(fc, *ranges[ob]):
                    outside += 1
                if mod is None:
                    mod = fc.modifiers.new('CYCLES')
                mod.mode_before = mod.mode_after = self.mode
                fc.update()
                if self.mode == 'REPEAT' and abs(loop_jump(fc)) > CLOSED_TOL:
                    open_loops += 1
        refresh(context)

        msg = "Looped %d F-curve(s) on %d object(s)" % (len(all_curves) - endless,
                                                        len(per_object))
        notes = []
        if endless:
            notes.append("%d already endless (Repeat with Offset) left as they are"
                         % endless)
        if outside:
            notes.append("%d have keys outside the scene range" % outside)
        if open_loops:
            notes.append("%d end on a different value than they start and will "
                         "jump at the loop (use Close Loop, or Repeat with Offset)"
                         % open_loops)
        if notes:
            self.report({'WARNING'}, msg + "; " + "; ".join(notes))
        else:
            self.report({'INFO'}, msg)
        return {'FINISHED'}


class BATCHANIM_OT_remove_cycles(Operator):
    bl_idname = "batchanim.remove_cycles"
    bl_label = "Remove Cycles"
    bl_description = "Remove the Cycles modifiers from the selected objects' F-curves"
    bl_options = {'REGISTER', 'UNDO'}

    channels: EnumProperty(name="Channels", items=CHANNEL_ITEMS, default='ALL')
    include_data: BoolProperty(name="Include Data & Materials", default=True)

    @classmethod
    def poll(cls, context):
        return bool(context.selected_objects)

    def execute(self, context):
        count = 0
        per_object = unique_curves(context.selected_objects, self.channels, self.include_data)
        for curves in per_object.values():
            for fc in curves:
                for mod in [m for m in fc.modifiers if m.type == 'CYCLES']:
                    fc.modifiers.remove(mod)
                    count += 1
                fc.update()
        refresh(context)
        self.report({'INFO'}, "Removed %d Cycles modifier(s)" % count)
        return {'FINISHED'}


class BATCHANIM_OT_close_loop(Operator):
    bl_idname = "batchanim.close_loop"
    bl_label = "Close Loop"
    bl_description = ("Give the last key of each F-curve the value of its first key, "
                      "so a repeating loop has no jump. Whole turns of a rotation "
                      "are kept")
    bl_options = {'REGISTER', 'UNDO'}

    channels: EnumProperty(name="Channels", items=CHANNEL_ITEMS, default='ALL')
    include_data: BoolProperty(name="Include Data & Materials", default=False)

    @classmethod
    def poll(cls, context):
        return bool(context.selected_objects)

    def execute(self, context):
        count = 0
        per_object = unique_curves(context.selected_objects, self.channels,
                                   self.include_data, min_keys=2)
        for curves in per_object.values():
            for fc in curves:
                jump = loop_jump(fc)
                if abs(jump) > CLOSED_TOL:
                    move_key(fc.keyframe_points[-1], dy=-jump)
                    fc.update()
                    count += 1
        refresh(context)
        self.report({'INFO'}, "Closed %d F-curve(s)" % count)
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# Offset / stagger

def order_objects(context, objects, order, reverse=False, seed=0):
    objects = list(objects)
    if order == 'NAME':
        objects.sort(key=lambda ob: natural_key(ob.name))
    elif order in {'X', 'Y', 'Z'}:
        i = "XYZ".index(order)
        objects.sort(key=lambda ob: (ob.matrix_world.translation[i], natural_key(ob.name)))
    elif order == 'DISTANCE':
        active = context.view_layer.objects.active
        origin = (active.matrix_world.translation if active is not None
                  else context.scene.cursor.location)
        objects.sort(key=lambda ob: ((ob.matrix_world.translation - origin).length,
                                     natural_key(ob.name)))
    else:
        objects.sort(key=lambda ob: natural_key(ob.name))
        random.Random(seed).shuffle(objects)
    if reverse:
        objects.reverse()
    return objects


def make_action_single_user(idb):
    ad = idb.animation_data
    slot_id = ad.action_slot.identifier if getattr(ad, "action_slot", None) else None
    ad.action = ad.action.copy()
    if slot_id and (ad.action_slot is None or ad.action_slot.identifier != slot_id):
        ad.action_slot = next(s for s in ad.action.slots if s.identifier == slot_id)


class BATCHANIM_OT_offset(Operator):
    bl_idname = "batchanim.offset"
    bl_label = "Offset Animation"
    bl_description = ("Shift the keys of each selected object in time, adding Step "
                      "frames per object in the chosen order")
    bl_options = {'REGISTER', 'UNDO'}

    order: EnumProperty(name="Order", items=ORDER_ITEMS, default='NAME')
    reverse: BoolProperty(name="Reverse", default=False)
    first: FloatProperty(name="First Offset", default=0.0, step=100, precision=1,
                         description="Frames added to the first object")
    step: FloatProperty(name="Step", default=5.0, step=100, precision=1,
                        description="Extra frames for each next object")
    seed: IntProperty(name="Seed", default=0, min=0)
    include_data: BoolProperty(
        name="Include Data & Materials", default=True,
        description="Shift the objects' data, shape key and material animation too")
    single_user: BoolProperty(
        name="Separate Shared Actions", default=True,
        description="Objects sharing one action (linked animation) get their own "
                    "copy, so each can be shifted by its own amount")

    @classmethod
    def poll(cls, context):
        return bool(context.selected_objects)

    def ordered(self, context):
        objects = [ob for ob in context.selected_objects
                   if object_fcurves(ob, 'ALL', self.include_data)]
        return order_objects(context, objects, self.order, self.reverse, self.seed)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.prop(self, "order")
        if self.order == 'RANDOM':
            layout.prop(self, "seed")
        layout.prop(self, "reverse")
        layout.prop(self, "first")
        layout.prop(self, "step")
        layout.prop(self, "include_data")
        layout.prop(self, "single_user")

    def execute(self, context):
        objects = self.ordered(context)
        if not objects:
            self.report({'WARNING'}, "No animated objects selected")
            return {'CANCELLED'}
        offsets = [self.first + self.step * i for i in range(len(objects))]
        if self.single_user and self.step:
            # split linked object animation before anything moves
            users = set()
            for ob in objects:
                bag = channelbag(ob)
                if bag is None:
                    continue
                if bag.as_pointer() in users:
                    make_action_single_user(ob)
                    bag = channelbag(ob)
                users.add(bag.as_pointer())

        shifted = {}  # channelbag pointer -> offset applied
        shared = 0
        for ob, offset in zip(objects, offsets):
            for idb in animated_ids(ob, self.include_data):
                bag = channelbag(idb)
                if bag is None:
                    continue
                ptr = bag.as_pointer()
                if ptr in shifted:
                    if abs(shifted[ptr] - offset) > 1e-6:
                        shared += 1
                    continue
                shifted[ptr] = offset
                if offset:
                    for fc in bag.fcurves:
                        for kp in fc.keyframe_points:
                            move_key(kp, dx=offset)
                        fc.update()
        refresh(context)
        msg = "Offset %d object(s), %g to %g frames" % (
            len(objects), self.first, self.first + self.step * (len(objects) - 1))
        if shared:
            self.report({'WARNING'}, msg + "; %d shared action(s) were shifted only "
                        "once (shared data or materials)" % shared)
        else:
            self.report({'INFO'}, msg)
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# Spin

def frames_per_turn(scene, speed_mode, rpm, turns):
    if speed_mode == 'RPM':
        fps = scene.render.fps / scene.render.fps_base
        return 60.0 * fps / rpm
    return (scene.frame_end - scene.frame_start + 1) / turns


def current_rotation(ob):
    mode = ob.rotation_mode
    if mode == 'QUATERNION':
        return Quaternion(ob.rotation_quaternion).normalized()
    if mode == 'AXIS_ANGLE':
        angle, *axis = ob.rotation_axis_angle
        return Quaternion(Vector(axis), angle)
    return ob.rotation_euler.to_quaternion()


def prepare_spin_axis(ob, axis):
    """Make rotation_euler[axis] turn the object about its own axis.
    Returns None when ready, else the reason it can't be done."""
    others = [fc for _idb, fc in object_fcurves(ob, 'ROTATION')
              if not (fc.data_path == "rotation_euler" and fc.array_index == axis)]
    mode = ob.rotation_mode
    if mode in EULER_ORDERS:
        if mode[0] == "XYZ"[axis]:
            return None
        euler = ob.rotation_euler
        if not others and all(abs(euler[i]) < 1e-7 for i in range(3) if i != axis):
            return None  # turned about this axis only, so any order is local
    if others:
        return "its rotation is already animated"
    rot = current_rotation(ob)
    order = AXIS_FIRST_ORDER[axis]
    ob.rotation_mode = order
    ob.rotation_euler = rot.to_euler(order)
    return None


class BATCHANIM_OT_spin(Operator):
    bl_idname = "batchanim.spin"
    bl_label = "Add Spin"
    bl_description = ("Rotate the selected objects endlessly about their own axis "
                      "(linear keys + Cycles with offset)")
    bl_options = {'REGISTER', 'UNDO'}

    axis: EnumProperty(name="Axis", items=AXIS_ITEMS, default='2')
    direction: EnumProperty(
        name="Direction", default='POS',
        items=(('POS', "Positive", "Counter-clockwise looking down the axis "
                                   "(right-hand rule)"),
               ('NEG', "Negative", "Clockwise looking down the axis")))
    speed_mode: EnumProperty(
        name="Speed", default='RPM',
        items=(('RPM', "RPM", "Revolutions per minute at the scene frame rate"),
               ('TURNS', "Turns per Range",
                "Whole turns over the scene frame range, for a seamless loop")))
    rpm: FloatProperty(name="RPM", default=30.0, min=0.001, soft_max=3000.0)
    turns: FloatProperty(name="Turns", default=1.0, min=0.001, soft_max=100.0)

    @classmethod
    def poll(cls, context):
        return bool(context.selected_objects)

    def execute(self, context):
        scene = context.scene
        axis = int(self.axis)
        period = frames_per_turn(scene, self.speed_mode, self.rpm, self.turns)
        start = float(scene.frame_start)
        delta = math.tau if self.direction == 'POS' else -math.tau
        done, skipped = 0, []
        for ob in context.selected_objects:
            bag = channelbag(ob)
            if bag is not None:
                old = bag.fcurves.find("rotation_euler", index=axis)
                if old is not None:
                    bag.fcurves.remove(old)
            reason = prepare_spin_axis(ob, axis)
            if reason:
                skipped.append("%s (%s)" % (ob.name, reason))
                continue
            value = ob.rotation_euler[axis]
            ob.keyframe_insert("rotation_euler", index=axis, frame=start)
            fc = channelbag(ob).fcurves.find("rotation_euler", index=axis)
            fc.keyframe_points.insert(start + period, value + delta)
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR'
            for mod in [m for m in fc.modifiers if m.type == 'CYCLES']:
                fc.modifiers.remove(mod)
            mod = fc.modifiers.new('CYCLES')
            mod.mode_before = mod.mode_after = 'REPEAT_OFFSET'
            fc.update()
            done += 1
        refresh(context)
        msg = "Spinning %d object(s), %.4g frames per turn" % (done, period)
        if skipped:
            self.report({'WARNING'}, msg + "; skipped: " + ", ".join(skipped[:5])
                        + (" ..." if len(skipped) > 5 else ""))
        else:
            self.report({'INFO'}, msg)
        return {'FINISHED'} if done else {'CANCELLED'}


class BATCHANIM_OT_clear_spin(Operator):
    bl_idname = "batchanim.clear_spin"
    bl_label = "Clear Spin"
    bl_description = "Delete the rotation animation of this axis on the selected objects"
    bl_options = {'REGISTER', 'UNDO'}

    axis: EnumProperty(name="Axis", items=AXIS_ITEMS, default='2')

    @classmethod
    def poll(cls, context):
        return bool(context.selected_objects)

    def execute(self, context):
        count = 0
        for ob in context.selected_objects:
            bag = channelbag(ob)
            fc = bag.fcurves.find("rotation_euler", index=int(self.axis)) if bag else None
            if fc is not None:
                bag.fcurves.remove(fc)
                count += 1
        refresh(context)
        self.report({'INFO'}, "Cleared %d spin(s)" % count)
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# Ease editor: cubic Bezier eases (x1, y1, x2, y2) in a 0-1 segment, like CSS

BUILTIN_EASES = (
    ('LINEAR', "Linear", (0.0, 0.0, 1.0, 1.0)),
    ('SMOOTH', "Smooth", (0.42, 0.0, 0.58, 1.0)),
    ('SINE_IN', "Sine In", (0.12, 0.0, 0.39, 0.0)),
    ('SINE_OUT', "Sine Out", (0.61, 1.0, 0.88, 1.0)),
    ('SINE_INOUT', "Sine In-Out", (0.37, 0.0, 0.63, 1.0)),
    ('CUBIC_IN', "Cubic In", (0.32, 0.0, 0.67, 0.0)),
    ('CUBIC_OUT', "Cubic Out", (0.33, 1.0, 0.68, 1.0)),
    ('CUBIC_INOUT', "Cubic In-Out", (0.65, 0.0, 0.35, 1.0)),
    ('QUINT_IN', "Quint In", (0.64, 0.0, 0.78, 0.0)),
    ('QUINT_OUT', "Quint Out", (0.22, 1.0, 0.36, 1.0)),
    ('QUINT_INOUT', "Quint In-Out", (0.83, 0.0, 0.17, 1.0)),
    ('EXPO_IN', "Expo In", (0.7, 0.0, 0.84, 0.0)),
    ('EXPO_OUT', "Expo Out", (0.16, 1.0, 0.3, 1.0)),
    ('EXPO_INOUT', "Expo In-Out", (0.87, 0.0, 0.13, 1.0)),
    ('ANTICIPATE', "Anticipate", (0.36, 0.0, 0.66, -0.56)),
    ('OVERSHOOT', "Overshoot", (0.34, 1.56, 0.64, 1.0)),
    ('ANTIC_OVER', "Anticipate + Overshoot", (0.68, -0.6, 0.32, 1.6)),
)
BUILTIN_EASE_VALUES = {key: vals for key, _name, vals in BUILTIN_EASES}
USER_PREFIX = "USER:"
EASE_TARGETS = (
    ('SELECTED', "Selected",
     "Segments between keys selected in the Timeline, Dope Sheet or Graph Editor"),
    ('PLAYHEAD', "Playhead", "The segment the playhead is in"),
    ('ALL', "All", "Every key segment of the selected objects"),
)
PREVIEW_SIZE = 128
ICON_SIZE = 32

_previews = None        # bpy.utils.previews collection
_ease_items = []        # enum items; kept alive here (dynamic enum rule)
_live = {"values": None}


def presets_path():
    folder = bpy.utils.user_resource('CONFIG', path="batch_anim_tools", create=True)
    return os.path.join(folder, "ease_presets.json")


def load_user_presets():
    try:
        with open(presets_path(), encoding="utf-8") as fh:
            data = json.load(fh)
        return [(p["name"], tuple(float(v) for v in p["ease"])) for p in data
                if isinstance(p, dict) and len(p.get("ease", ())) == 4]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def save_user_presets(presets):
    with open(presets_path(), "w", encoding="utf-8") as fh:
        json.dump([{"name": n, "ease": list(v)} for n, v in presets], fh, indent=1)


def ease_values(key):
    if key in BUILTIN_EASE_VALUES:
        return BUILTIN_EASE_VALUES[key]
    if key.startswith(USER_PREFIX):
        name = key[len(USER_PREFIX):]
        for n, vals in load_user_presets():
            if n == name:
                return vals
    return None


def ease_pixels(ease, size, handles):
    """RGBA floats (bottom row first) drawing the ease curve."""
    import numpy as np
    x1, y1, x2, y2 = ease
    t = np.linspace(0.0, 1.0, 72 if handles else (48 if size > 48 else 24))
    u = 1.0 - t
    bx = 3 * u * u * t * x1 + 3 * u * t * t * x2 + t ** 3
    by = 3 * u * u * t * y1 + 3 * u * t * t * y2 + t ** 3
    lo = min(0.0, float(by.min()))
    hi = max(1.0, float(by.max()))
    if handles:
        lo, hi = min(lo, y1, y2), max(hi, y1, y2)
    pad = (hi - lo) * 0.1
    lo, hi = lo - pad, hi + pad
    margin = size * 0.12

    def px(x):
        return margin + np.asarray(x, dtype=float) * (size - 2 * margin)

    def py(y):
        return (np.asarray(y, dtype=float) - lo) / (hi - lo) * size

    gy, gx = np.mgrid[0:size, 0:size]
    gx = gx.reshape(-1, 1) + 0.5
    gy = gy.reshape(-1, 1) + 0.5

    def seg_dist(ax, ay, bx_, by_):
        ax, ay, bx_, by_ = (np.atleast_1d(v)[None, :] for v in (ax, ay, bx_, by_))
        dx, dy = bx_ - ax, by_ - ay
        l2 = np.maximum(dx * dx + dy * dy, 1e-12)
        k = np.clip(((gx - ax) * dx + (gy - ay) * dy) / l2, 0.0, 1.0)
        return np.sqrt((gx - ax - k * dx) ** 2 + (gy - ay - k * dy) ** 2).min(axis=1)

    img = np.empty((size * size, 4))
    img[:] = (0.09, 0.09, 0.09, 1.0)

    def paint(dist, width, color):
        a = np.clip(width * 0.5 + 0.5 - dist, 0.0, 1.0)[:, None] * color[3]
        img[:, :3] = img[:, :3] * (1.0 - a) + np.array(color[:3]) * a

    unit = size / 64.0
    box_x = [0, 1, 1, 0]
    box_y = [0, 0, 1, 1]
    paint(seg_dist(px(box_x), py(box_y), px(box_x[1:] + box_x[:1]),
                   py(box_y[1:] + box_y[:1])), unit * 0.8, (0.32, 0.32, 0.32, 1.0))
    paint(seg_dist(px(0), py(0), px(1), py(1)), unit * 0.8, (0.22, 0.22, 0.22, 1.0))
    if handles:
        orange = (0.95, 0.55, 0.15, 1.0)
        paint(seg_dist(px([0, 1]), py([0, 1]), px([x1, x2]), py([y1, y2])),
              unit * 0.9, orange)
        for hx, hy in ((x1, y1), (x2, y2)):
            d = np.sqrt((gx[:, 0] - px(hx)) ** 2 + (gy[:, 0] - py(hy)) ** 2)
            paint(d, unit * 4.0, orange)
    cx, cy = px(bx), py(by)
    paint(seg_dist(cx[:-1], cy[:-1], cx[1:], cy[1:]), unit * 2.2, (0.95, 0.95, 0.95, 1.0))
    return img.astype(np.float32).ravel()  # foreach_set wants 32-bit floats


def set_preview(name, ease, handles):
    prev = _previews.get(name) or _previews.new(name)
    prev.image_size = (PREVIEW_SIZE, PREVIEW_SIZE)
    prev.image_pixels_float.foreach_set(ease_pixels(ease, PREVIEW_SIZE, handles))
    prev.icon_size = (ICON_SIZE, ICON_SIZE)
    prev.icon_pixels_float.foreach_set(ease_pixels(ease, ICON_SIZE, False))
    return prev.icon_id


def rebuild_ease_items(render=True):
    """Enum items for the presets; thumbnails are drawn on first use so
    registering (Blender start-up) stays fast."""
    _ease_items.clear()
    entries = [(key, name, vals) for key, name, vals in BUILTIN_EASES]
    entries += [(USER_PREFIX + n, n, v) for n, v in load_user_presets()]
    for number, (key, name, vals) in enumerate(entries):
        icon = 0
        if render and _previews is not None:
            icon = set_preview("ease_" + key, vals, False)
        _ease_items.append((key, name, "cubic-bezier(%.2f, %.2f, %.2f, %.2f)" % vals,
                            icon, number))
    _live["thumbs"] = render


def ease_items(self, context):
    if not _live.get("thumbs") and _previews is not None:
        rebuild_ease_items()
    return _ease_items


def live_preview_icon(settings):
    """Icon of the curve the sliders describe, redrawn when they change."""
    values = tuple(round(v, 4) for v in settings.ease)
    dragging = _editor is not None and _editor.drag is not None
    if "ease_live" in _previews and dragging:
        return _previews["ease_live"].icon_id  # redrawn on release, keeps drags smooth
    if _live["values"] != values or "ease_live" not in _previews:
        set_preview("ease_live", values, True)
        _live["values"] = values
    return _previews["ease_live"].icon_id


def on_ease_preset(self, context):
    vals = ease_values(self.ease_preset)
    if vals is not None:
        self.ease = vals


def key_index(fc, frame):
    for i, kp in enumerate(fc.keyframe_points):
        if abs(kp.co.x - frame) < 1e-3:
            return i
    return None


def free_handle(kp, side):
    """Make one handle free without moving it; an Aligned partner would
    otherwise swing round to follow it."""
    other = "left" if side == "right" else "right"
    if getattr(kp, "handle_%s_type" % other) in {'ALIGNED', 'AUTO', 'AUTO_CLAMPED'}:
        setattr(kp, "handle_%s_type" % other, 'FREE')
    setattr(kp, "handle_%s_type" % side, 'FREE')


def ease_segment(fc, i, ease):
    """Shape the segment from key i to key i + 1 with a cubic-bezier ease."""
    pts = fc.keyframe_points
    a, b = pts[i], pts[i + 1]
    x1, y1, x2, y2 = ease
    x1, x2 = min(max(x1, 0.0), 1.0), min(max(x2, 0.0), 1.0)
    dt = b.co.x - a.co.x
    dv = b.co.y - a.co.y
    a.interpolation = 'BEZIER'
    free_handle(a, "right")
    free_handle(b, "left")
    a.handle_right = (a.co.x + x1 * dt, a.co.y + y1 * dv)
    b.handle_left = (a.co.x + x2 * dt, a.co.y + y2 * dv)


def target_segments(fc, target, frame):
    pts = fc.keyframe_points
    out = []
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        if target == 'SELECTED':
            hit = a.select_control_point and b.select_control_point
        elif target == 'PLAYHEAD':
            hit = a.co.x <= frame < b.co.x
        else:
            hit = True
        if hit:
            out.append(i)
    return out


NO_SEGMENT_HINT = {
    'SELECTED': "No selected keys pairs on the selected objects. Select keys in the "
                "Timeline, Dope Sheet or Graph Editor, or apply to All Keys",
    'PLAYHEAD': "The playhead is not between two keys of the selected objects",
    'ALL': "The selected objects have no keys to ease",
}


def collect_segments(context, target, include_data=True):
    """[(fcurve, key index)] of the segments an ease is applied to."""
    frame = context.scene.frame_current + context.scene.frame_subframe
    per_object = unique_curves(context.selected_objects, 'ALL', include_data, min_keys=2)
    return [(fc, i) for curves in per_object.values() for fc in curves
            for i in target_segments(fc, target, frame)]


def apply_to_segments(segments, ease):
    curves = {}
    for fc, i in segments:
        ease_segment(fc, i, ease)
        curves[fc.as_pointer()] = fc
    for fc in curves.values():
        fc.update()


def snapshot_keys(segments):
    """Everything an ease changes on the keys of these segments."""
    snap = {}
    for fc, i in segments:
        for k in (i, i + 1):
            if (fc.as_pointer(), k) not in snap:
                kp = fc.keyframe_points[k]
                snap[fc.as_pointer(), k] = (
                    fc, k, kp.interpolation, kp.easing, kp.handle_left_type,
                    kp.handle_right_type, tuple(kp.handle_left), tuple(kp.handle_right))
    return list(snap.values())


def restore_keys(snapshot):
    curves = {}
    for fc, k, interp, easing, left_type, right_type, left, right in snapshot:
        kp = fc.keyframe_points[k]
        kp.handle_left_type = kp.handle_right_type = 'FREE'
        kp.handle_left, kp.handle_right = left, right
        kp.handle_left_type, kp.handle_right_type = left_type, right_type
        kp.interpolation, kp.easing = interp, easing
        curves[fc.as_pointer()] = fc
    for fc in curves.values():
        fc.update()


class BATCHANIM_OT_apply_ease(Operator):
    bl_idname = "batchanim.apply_ease"
    bl_label = "Apply Ease"
    bl_description = ("Shape the chosen key segments with this ease curve "
                      "(sets their Bezier handles, still editable in the Graph Editor)")
    bl_options = {'REGISTER', 'UNDO'}

    ease: FloatVectorProperty(name="Ease", size=4, default=(0.42, 0.0, 0.58, 1.0))
    target: EnumProperty(name="Apply To", items=EASE_TARGETS, default='SELECTED')
    include_data: BoolProperty(name="Include Data & Materials", default=True)

    @classmethod
    def poll(cls, context):
        return bool(context.selected_objects)

    def execute(self, context):
        segments = collect_segments(context, self.target, self.include_data)
        if not segments:
            self.report({'WARNING'}, NO_SEGMENT_HINT[self.target])
            return {'CANCELLED'}
        apply_to_segments(segments, tuple(self.ease))
        refresh(context)
        self.report({'INFO'}, "Eased %d segment(s)" % len(segments))
        return {'FINISHED'}


class BATCHANIM_OT_set_interpolation(Operator):
    bl_idname = "batchanim.set_interpolation"
    bl_label = "Set Interpolation"
    bl_description = "Set the interpolation of the chosen key segments"
    bl_options = {'REGISTER', 'UNDO'}

    interpolation: EnumProperty(
        name="Interpolation", default='BEZIER',
        items=(('CONSTANT', "Constant", "Hold, then jump"),
               ('LINEAR', "Linear", "Constant speed"),
               ('BEZIER', "Auto", "Smooth Bezier with automatic (clamped) handles"),
               ('BOUNCE', "Bounce", "Bounces into the next key"),
               ('ELASTIC', "Elastic", "Springs into the next key")))
    target: EnumProperty(name="Apply To", items=EASE_TARGETS, default='SELECTED')
    include_data: BoolProperty(name="Include Data & Materials", default=True)

    @classmethod
    def poll(cls, context):
        return bool(context.selected_objects)

    def execute(self, context):
        frame = context.scene.frame_current + context.scene.frame_subframe
        per_object = unique_curves(context.selected_objects, 'ALL', self.include_data,
                                   min_keys=2)
        count = 0
        for curves in per_object.values():
            for fc in curves:
                segments = target_segments(fc, self.target, frame)
                pts = fc.keyframe_points
                for i in segments:
                    a, b = pts[i], pts[i + 1]
                    a.interpolation = self.interpolation
                    if self.interpolation in {'BOUNCE', 'ELASTIC'}:
                        a.easing = 'EASE_OUT'
                    elif self.interpolation == 'BEZIER':
                        a.handle_right_type = b.handle_left_type = 'AUTO_CLAMPED'
                        if a.handle_left_type == 'FREE':
                            a.handle_left_type = 'AUTO_CLAMPED'
                        if b.handle_right_type == 'FREE':
                            b.handle_right_type = 'AUTO_CLAMPED'
                if segments:
                    fc.update()
                    count += len(segments)
        if not count:
            self.report({'WARNING'}, NO_SEGMENT_HINT[self.target])
            return {'CANCELLED'}
        refresh(context)
        self.report({'INFO'}, "%d segment(s) set to %s"
                    % (count, self.interpolation.title()))
        return {'FINISHED'}


class BATCHANIM_OT_save_ease(Operator):
    bl_idname = "batchanim.save_ease"
    bl_label = "Save Ease Preset"
    bl_description = "Save the current curve as a preset (kept for all files)"

    name: StringProperty(name="Name", default="My Ease")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        name = self.name.strip()
        if not name:
            self.report({'ERROR'}, "Give the preset a name")
            return {'CANCELLED'}
        settings = context.scene.batch_anim
        presets = [p for p in load_user_presets() if p[0] != name]
        presets.append((name, tuple(round(v, 4) for v in settings.ease)))
        save_user_presets(presets)
        rebuild_ease_items()
        settings.ease_preset = USER_PREFIX + name
        self.report({'INFO'}, "Saved ease preset '%s'" % name)
        return {'FINISHED'}


class BATCHANIM_OT_delete_ease(Operator):
    bl_idname = "batchanim.delete_ease"
    bl_label = "Delete Ease Preset"
    bl_description = "Delete the selected saved preset (built-in ones stay)"

    @classmethod
    def poll(cls, context):
        return context.scene.batch_anim.ease_preset.startswith(USER_PREFIX)

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        settings = context.scene.batch_anim
        name = settings.ease_preset[len(USER_PREFIX):]
        save_user_presets([p for p in load_user_presets() if p[0] != name])
        values = tuple(settings.ease)
        settings.ease_preset = 'SMOOTH'
        settings.ease = values  # keep the curve on screen
        rebuild_ease_items()
        self.report({'INFO'}, "Deleted ease preset '%s'" % name)
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# Interactive ease editor: a modal overlay beside the sidebar with draggable
# handles (panels can't host custom drawing)

VIEW_MIN, VIEW_MAX = -0.7, 1.7      # value range shown around the 0-1 box
SPACING_DOTS = 13
EDITOR_BUTTONS = (('LIVE', "Live"), ('MIRROR', "Mirror"), ('RESET', "Reset"),
                  ('DONE', "Done"))
# events the viewport keeps while the editor is open (navigation, playback,
# frame stepping); everything else is held, so nothing can delete the keys
# the editor is shaping
NAV_EVENTS = {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'WHEELINMOUSE',
              'WHEELOUTMOUSE', 'TRACKPADPAN', 'TRACKPADZOOM', 'MOUSEROTATE',
              'MOUSESMARTZOOM', 'INBETWEEN_MOUSEMOVE', 'WINDOW_DEACTIVATE',
              'TIMER', 'TIMER0', 'TIMER1', 'TIMER2', 'TIMER_JOBS', 'TIMER_AUTOSAVE',
              'TIMER_REPORT', 'TIMERREGION', 'NONE'}
PLAIN_KEY_EVENTS = {'SPACE', 'LEFT_ARROW', 'RIGHT_ARROW', 'UP_ARROW', 'DOWN_ARROW'}

_editor = None  # the open EaseEditor, if any


def bezier_point(ease, u):
    x1, y1, x2, y2 = ease
    w = 1.0 - u
    return (3 * w * w * u * x1 + 3 * w * u * u * x2 + u ** 3,
            3 * w * w * u * y1 + 3 * w * u * u * y2 + u ** 3)


def ease_value_at(ease, x):
    """Value of the ease at time fraction x (0-1)."""
    x1, y1, x2, y2 = ease
    clamped = (min(max(x1, 0.0), 1.0), y1, min(max(x2, 0.0), 1.0), y2)
    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = (lo + hi) * 0.5
        if bezier_point(clamped, mid)[0] < x:
            lo = mid
        else:
            hi = mid
    return bezier_point(clamped, (lo + hi) * 0.5)[1]


class EaseEditor:
    """State of the open editor; plain Python so the draw callback never
    touches a freed operator."""

    def __init__(self, area, scale, anchor_y, ease, segments, live, preset):
        self.area = area
        self.scale = scale
        self.anchor_y = anchor_y
        self.ease = list(ease)
        self.original = tuple(ease)
        self.preset = preset
        self.segments = segments
        self.snapshot = snapshot_keys(segments)
        self.live = live and bool(segments)
        self.applied = False
        self.hover = None
        self.drag = None
        self.last_handle = 0
        self.last_apply = 0.0
        self.handler = None

    # -- regions and layout (recomputed each time: the area may be resized)
    def regions(self):
        win = ui = None
        for region in self.area.regions:
            if region.type == 'WINDOW':
                win = region
            elif region.type == 'UI':
                ui = region
        return win, ui

    def layout(self):
        s = self.scale
        win, ui = self.regions()
        pad, title_h, strip_h, btn_h, hint_h = 12 * s, 22 * s, 30 * s, 24 * s, 16 * s
        side = 26 * s
        fixed = title_h + strip_h + btn_h + hint_h + pad * 5
        span = VIEW_MAX - VIEW_MIN
        box = 200 * s
        room = win.height - 90 * s
        if box * span + fixed > room:
            box = max(70 * s, (room - fixed) / span)
        graph_h = box * span
        width = box + side + 2 * pad + 8 * s
        height = graph_h + fixed
        if ui is not None and ui.width > 1:
            if ui.x > win.x + win.width * 0.5:
                x0 = ui.x - win.x - width - 10 * s
            else:
                x0 = ui.x + ui.width - win.x + 10 * s
        else:
            x0 = win.width - width - 20 * s
        x0 = min(max(x0, 10 * s), max(10 * s, win.width - width - 10 * s))
        y0 = self.anchor_y - height * 0.5
        y0 = min(max(y0, 10 * s), max(10 * s, win.height - height - 60 * s))
        top = y0 + height
        gx = x0 + pad + side
        graph_top = top - pad - title_h - pad * 0.5
        graph_bottom = graph_top - graph_h
        strip_y = graph_bottom - pad - strip_h
        btn_y = strip_y - pad * 0.6 - btn_h
        hint_y = btn_y - pad * 0.5 - hint_h
        inner_w = width - 2 * pad
        btn_w = inner_w / len(EDITOR_BUTTONS)
        buttons = {key: (x0 + pad + i * btn_w, btn_y, btn_w, btn_h)
                   for i, (key, _label) in enumerate(EDITOR_BUTTONS)}
        return {
            "win": win, "rect": (x0, y0, width, height), "pad": pad,
            "gx": gx, "box": box, "graph_bottom": graph_bottom, "graph_h": graph_h,
            "title_y": top - pad - title_h, "title_h": title_h,
            "strip": (x0 + pad + side, strip_y, box, strip_h),
            "buttons": buttons, "hint_y": hint_y,
        }

    @staticmethod
    def to_screen(lay, x, y):
        return (lay["gx"] + x * lay["box"],
                lay["graph_bottom"] + (y - VIEW_MIN) / (VIEW_MAX - VIEW_MIN) * lay["graph_h"])

    @staticmethod
    def to_ease(lay, sx, sy):
        return ((sx - lay["gx"]) / lay["box"],
                VIEW_MIN + (sy - lay["graph_bottom"]) / lay["graph_h"] * (VIEW_MAX - VIEW_MIN))

    def handle_screen(self, lay, which):
        return self.to_screen(lay, self.ease[2 * which], self.ease[2 * which + 1])

    def hit(self, lay, mx, my):
        """'H0'/'H1' (a handle), a button key, 'GRAPH', 'PANEL' or None."""
        x0, y0, w, h = lay["rect"]
        if not (x0 <= mx <= x0 + w and y0 <= my <= y0 + h):
            return None
        radius = 11 * self.scale
        best, best_d = None, radius
        for which in (0, 1):
            hx, hy = self.handle_screen(lay, which)
            d = math.hypot(mx - hx, my - hy)
            if d <= best_d:
                best, best_d = "H%d" % which, d
        if best:
            return best
        for key, (bx, by, bw, bh) in lay["buttons"].items():
            if bx <= mx <= bx + bw and by <= my <= by + bh:
                return key
        if (lay["gx"] - 6 * self.scale <= mx <= lay["gx"] + lay["box"] + 6 * self.scale
                and lay["graph_bottom"] <= my <= lay["graph_bottom"] + lay["graph_h"]):
            return "GRAPH"
        return "PANEL"

    # -- editing
    def set_handle(self, which, x, y, snap):
        if snap:
            x, y = round(x * 20.0) / 20.0, round(y * 20.0) / 20.0
        self.ease[2 * which] = min(max(x, 0.0), 1.0)
        self.ease[2 * which + 1] = min(max(y, VIEW_MIN), VIEW_MAX)
        self.last_handle = which

    def mirror(self):
        if self.last_handle == 0:
            self.ease[2], self.ease[3] = 1.0 - self.ease[0], 1.0 - self.ease[1]
        else:
            self.ease[0], self.ease[1] = 1.0 - self.ease[2], 1.0 - self.ease[3]

    def apply_live(self, force=False):
        if not self.live:
            return
        now = time.perf_counter()
        if force or now - self.last_apply > 0.03:
            apply_to_segments(self.segments, tuple(self.ease))
            self.applied = True
            self.last_apply = now

    def set_live(self, on):
        self.live = on and bool(self.segments)
        if self.live:
            self.apply_live(force=True)
        elif self.applied:
            restore_keys(self.snapshot)
            self.applied = False


def _gpu_tris(points, color):
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    batch = batch_for_shader(shader, 'TRIS', {"pos": [(x, y, 0.0) for x, y in points]})
    shader.bind()
    shader.uniform_float("color", color)
    batch.draw(shader)


def _gpu_lines(points, color, width, size, strip=True):
    shader = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    batch = batch_for_shader(shader, 'LINE_STRIP' if strip else 'LINES',
                             {"pos": [(x, y, 0.0) for x, y in points]})
    shader.bind()
    shader.uniform_float("viewportSize", size)
    shader.uniform_float("lineWidth", width)
    shader.uniform_float("color", color)
    batch.draw(shader)


def _rect_tris(x, y, w, h):
    return [(x, y), (x + w, y), (x + w, y + h), (x, y), (x + w, y + h), (x, y + h)]


def _rounded_tris(x, y, w, h, r):
    r = min(r, w * 0.5, h * 0.5)
    outline = []
    for cx, cy, a0 in ((x + w - r, y + r, -90), (x + w - r, y + h - r, 0),
                       (x + r, y + h - r, 90), (x + r, y + r, 180)):
        for k in range(7):
            a = math.radians(a0 + k * 15)
            outline.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    cx, cy = x + w * 0.5, y + h * 0.5
    tris = []
    for i in range(len(outline)):
        tris += [(cx, cy), outline[i], outline[(i + 1) % len(outline)]]
    return tris


def _circle_tris(cx, cy, r, segments=20):
    tris = []
    for i in range(segments):
        a0 = math.tau * i / segments
        a1 = math.tau * (i + 1) / segments
        tris += [(cx, cy), (cx + r * math.cos(a0), cy + r * math.sin(a0)),
                 (cx + r * math.cos(a1), cy + r * math.sin(a1))]
    return tris


def _text(x, y, text, size, color, align="LEFT"):
    blf.size(0, size)
    blf.color(0, *color)
    if align != "LEFT":
        width = blf.dimensions(0, text)[0]
        x -= width if align == "RIGHT" else width * 0.5
    blf.position(0, x, y, 0)
    blf.draw(0, text)


def draw_ease_editor(editor):
    try:
        if bpy.context.area != editor.area:
            return
        lay = editor.layout()
    except ReferenceError:
        return
    s = editor.scale
    win = lay["win"]
    size = (win.width, win.height)
    x0, y0, w, h = lay["rect"]
    ease = tuple(editor.ease)
    orange, orange_hot = (0.95, 0.55, 0.15, 1.0), (1.0, 0.78, 0.35, 1.0)
    text_col, dim_col = (0.88, 0.88, 0.88, 1.0), (0.6, 0.6, 0.6, 1.0)

    gpu.state.blend_set('ALPHA')
    _gpu_tris(_rounded_tris(x0, y0, w, h, 8 * s), (0.10, 0.10, 0.10, 0.94))

    # title + readout
    _text(x0 + lay["pad"], lay["title_y"] + 6 * s, "Ease Curve", 12 * s, text_col)
    _text(x0 + w - lay["pad"], lay["title_y"] + 6 * s, "%.2f, %.2f, %.2f, %.2f" % ease,
          11 * s, dim_col, "RIGHT")

    # graph: view band, 0-1 box, grid, diagonal
    gx, box = lay["gx"], lay["box"]
    gb, gh = lay["graph_bottom"], lay["graph_h"]
    _gpu_tris(_rect_tris(gx, gb, box, gh), (0.075, 0.075, 0.075, 1.0))
    bx0, by0 = editor.to_screen(lay, 0, 0)
    bx1, by1 = editor.to_screen(lay, 1, 1)
    _gpu_tris(_rect_tris(bx0, by0, bx1 - bx0, by1 - by0), (0.14, 0.14, 0.14, 1.0))
    grid = []
    for k in (0.25, 0.5, 0.75):
        gxk = editor.to_screen(lay, k, 0)[0]
        gyk = editor.to_screen(lay, 0, k)[1]
        grid += [(gxk, by0), (gxk, by1), (bx0, gyk), (bx1, gyk)]
    _gpu_lines(grid, (0.2, 0.2, 0.2, 1.0), 1.0 * s, size, strip=False)
    _gpu_lines([(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1), (bx0, by0)],
               (0.34, 0.34, 0.34, 1.0), 1.2 * s, size)
    _gpu_lines([(bx0, by0), (bx1, by1)], (0.24, 0.24, 0.24, 1.0), 1.0 * s, size)
    _text(gx - 6 * s, by0 - 4 * s, "0", 10 * s, dim_col, "RIGHT")
    _text(gx - 6 * s, by1 - 4 * s, "1", 10 * s, dim_col, "RIGHT")

    # handles
    h0 = editor.handle_screen(lay, 0)
    h1 = editor.handle_screen(lay, 1)
    _gpu_lines([(bx0, by0), h0], orange, 1.6 * s, size)
    _gpu_lines([(bx1, by1), h1], orange, 1.6 * s, size)

    # curve, clipped to the view band
    points = []
    for k in range(97):
        x, y = bezier_point(ease, k / 96.0)
        sx, sy = editor.to_screen(lay, x, min(max(y, VIEW_MIN), VIEW_MAX))
        points.append((sx, sy))
    _gpu_lines(points, (0.96, 0.96, 0.96, 1.0), 2.6 * s, size)

    for which, (hx, hy) in enumerate((h0, h1)):
        hot = editor.hover == "H%d" % which or (editor.drag is not None
                                                 and editor.drag[0] == which)
        _gpu_tris(_circle_tris(hx, hy, (7.0 if hot else 5.5) * s),
                  orange_hot if hot else orange)
        _gpu_tris(_circle_tris(hx, hy, 2.2 * s), (0.1, 0.1, 0.1, 1.0))

    # spacing chart: where the motion is at equal time steps
    sx0, sy, sw, sh = lay["strip"]
    mid_y = sy + sh * 0.45
    _gpu_lines([(sx0, mid_y), (sx0 + sw, mid_y)], (0.3, 0.3, 0.3, 1.0), 1.0 * s, size)
    ticks = []
    for k in range(SPACING_DOTS):
        tx = sx0 + sw * k / (SPACING_DOTS - 1)
        ticks += [(tx, mid_y - 7 * s), (tx, mid_y - 4 * s)]
    _gpu_lines(ticks, (0.32, 0.32, 0.32, 1.0), 1.0 * s, size, strip=False)
    dots = []
    for k in range(SPACING_DOTS):
        v = ease_value_at(ease, k / (SPACING_DOTS - 1))
        dx = min(max(sx0 + sw * v, x0 + 4 * s), x0 + w - 4 * s)
        dots += _circle_tris(dx, mid_y, 3.4 * s, 12)
    _gpu_tris(dots, (0.96, 0.96, 0.96, 1.0))
    _text(sx0, sy + sh - 2 * s, "Spacing", 9 * s, dim_col)

    # buttons
    for key, label in EDITOR_BUTTONS:
        bx, by, bw, bh = lay["buttons"][key]
        on = key == 'LIVE' and editor.live
        color = ((0.20, 0.42, 0.68, 1.0) if on else
                 (0.30, 0.30, 0.30, 1.0) if editor.hover == key else (0.22, 0.22, 0.22, 1.0))
        _gpu_tris(_rounded_tris(bx + 1.5 * s, by, bw - 3 * s, bh, 4 * s), color)
        if key == 'LIVE' and not editor.segments:
            label = "Live (no keys)"
        _text(bx + bw * 0.5, by + bh * 0.5 - 4 * s, label, 11 * s, text_col, "CENTER")

    _text(x0 + w * 0.5, lay["hint_y"] + 3 * s,
          "Shift snap  ·  Ctrl fine  ·  M mirror  ·  Esc cancel", 9.5 * s, dim_col,
          "CENTER")
    gpu.state.blend_set('NONE')


class BATCHANIM_OT_edit_ease(Operator):
    bl_idname = "batchanim.edit_ease"
    bl_label = "Edit Curve"
    bl_description = ("Open a larger ease editor beside the sidebar and drag its "
                      "handles. With Live on, the target keys follow while you drag "
                      "(press Space to play). Enter or click outside: done. Esc or "
                      "right-click: cancel")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return (_editor is None and context.area is not None
                and context.area.type == 'VIEW_3D')

    def invoke(self, context, event):
        global _editor
        area = context.area
        win = next((r for r in area.regions if r.type == 'WINDOW'), None)
        if win is None:
            return {'CANCELLED'}
        s = context.scene.batch_anim
        segments = collect_segments(context, s.ease_target) if context.selected_objects else []
        editor = EaseEditor(area, context.preferences.system.ui_scale,
                            event.mouse_y - win.y, s.ease, segments, s.ease_live,
                            s.ease_preset)
        editor.handler = bpy.types.SpaceView3D.draw_handler_add(
            draw_ease_editor, (editor,), 'WINDOW', 'POST_PIXEL')
        _editor = editor
        context.window_manager.modal_handler_add(self)
        self.redraw(context)
        return {'RUNNING_MODAL'}

    def redraw(self, context):
        for area in context.screen.areas:
            area.tag_redraw()

    def finish(self, context, cancel):
        global _editor
        editor = _editor
        _editor = None
        if editor is None:
            return
        if editor.handler is not None:
            bpy.types.SpaceView3D.draw_handler_remove(editor.handler, 'WINDOW')
        settings = context.scene.batch_anim
        settings.ease_live = editor.live if editor.segments else settings.ease_live
        if cancel:
            if editor.applied:
                restore_keys(editor.snapshot)
            settings.ease = editor.original
        else:
            settings.ease = tuple(editor.ease)
        self.redraw(context)

    def cancel(self, context):
        # closed by Blender (file load, window closed): just drop the overlay
        global _editor
        if _editor is not None and _editor.handler is not None:
            bpy.types.SpaceView3D.draw_handler_remove(_editor.handler, 'WINDOW')
        _editor = None

    def modal(self, context, event):
        editor = _editor
        if editor is None:
            return {'CANCELLED'}
        try:
            lay = editor.layout()
        except ReferenceError:
            self.cancel(context)
            return {'CANCELLED'}
        win = lay["win"]
        mx, my = event.mouse_x - win.x, event.mouse_y - win.y
        etype, value = event.type, event.value
        settings = context.scene.batch_anim

        if etype in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}:
            if editor.drag is not None:
                which, ax, ay, vx, vy, fine = editor.drag
                if event.ctrl != fine:
                    # re-anchor when Ctrl changes so the handle never jumps
                    vx, vy = editor.ease[2 * which], editor.ease[2 * which + 1]
                    ax, ay, fine = mx, my, event.ctrl
                    editor.drag = (which, ax, ay, vx, vy, fine)
                gain = 0.1 if fine else 1.0
                units_y = lay["graph_h"] / (VIEW_MAX - VIEW_MIN)
                editor.set_handle(which, vx + (mx - ax) * gain / lay["box"],
                                  vy + (my - ay) * gain / units_y, event.shift)
                settings.ease = tuple(editor.ease)
                editor.apply_live()
                self.redraw(context)
                return {'RUNNING_MODAL'}
            hover = editor.hit(lay, mx, my)
            if hover != editor.hover:
                editor.hover = hover
                editor.area.tag_redraw()
            return {'PASS_THROUGH'}

        if etype == 'LEFTMOUSE':
            if value == 'PRESS':
                target = editor.hit(lay, mx, my)
                if target is None:
                    # outside: done; let a click on the sidebar reach its button
                    in_window = 0 <= mx <= win.width and 0 <= my <= win.height
                    ui = editor.regions()[1]
                    on_sidebar = (ui is not None and ui.x <= event.mouse_x <= ui.x + ui.width
                                  and ui.y <= event.mouse_y <= ui.y + ui.height)
                    self.finish(context, cancel=False)
                    if on_sidebar or not in_window:
                        return {'FINISHED', 'PASS_THROUGH'}
                    return {'FINISHED'}
                if target in {"H0", "H1"}:
                    which = int(target[1])
                    editor.drag = (which, mx, my, editor.ease[2 * which],
                                   editor.ease[2 * which + 1], event.ctrl)
                elif target == "GRAPH":
                    # jump the nearest handle here, then drag it
                    x, y = editor.to_ease(lay, mx, my)
                    d = [math.hypot(x - editor.ease[0], y - editor.ease[1]),
                         math.hypot(x - editor.ease[2], y - editor.ease[3])]
                    which = 0 if d[0] <= d[1] else 1
                    editor.set_handle(which, x, y, event.shift)
                    editor.drag = (which, mx, my, editor.ease[2 * which],
                                   editor.ease[2 * which + 1], event.ctrl)
                    settings.ease = tuple(editor.ease)
                    editor.apply_live()
                elif target == 'LIVE':
                    editor.set_live(not editor.live)
                elif target == 'MIRROR':
                    self.mirror(editor, settings)
                elif target == 'RESET':
                    self.reset(editor, settings)
                elif target == 'DONE':
                    self.finish(context, cancel=False)
                    return {'FINISHED'}
                self.redraw(context)
                return {'RUNNING_MODAL'}
            if value == 'RELEASE' and editor.drag is not None:
                editor.drag = None
                editor.apply_live(force=True)
                self.redraw(context)
            return {'RUNNING_MODAL'}

        if value == 'PRESS':
            if etype in {'RET', 'NUMPAD_ENTER'}:
                self.finish(context, cancel=False)
                return {'FINISHED'}
            if etype in {'ESC', 'RIGHTMOUSE'}:
                self.finish(context, cancel=True)
                return {'CANCELLED'}
            if etype == 'M':
                self.mirror(editor, settings)
                self.redraw(context)
                return {'RUNNING_MODAL'}
            if etype == 'L':
                editor.set_live(not editor.live)
                self.redraw(context)
                return {'RUNNING_MODAL'}

        if etype in NAV_EVENTS or etype.startswith("NDOF"):
            return {'PASS_THROUGH'}
        if (etype in PLAIN_KEY_EVENTS
                and not (event.ctrl or event.alt or event.oskey)):
            return {'PASS_THROUGH'}
        return {'RUNNING_MODAL'}

    @staticmethod
    def mirror(editor, settings):
        editor.mirror()
        settings.ease = tuple(editor.ease)
        editor.apply_live(force=True)

    @staticmethod
    def reset(editor, settings):
        values = ease_values(editor.preset) or editor.original
        editor.ease = list(values)
        settings.ease = tuple(values)
        editor.apply_live(force=True)


# ---------------------------------------------------------------------------
# Motion presets

MOTION_ITEMS = (
    ('SLIDE_IN', "Slide In", "Slide into the current position from a direction",
     'FORWARD', 0),
    ('SLIDE_OUT', "Slide Out", "Slide away from the current position", 'BACK', 1),
    ('POP_IN', "Pop In", "Scale up from nothing with an overshoot", 'ZOOM_IN', 2),
    ('POP_OUT', "Pop Out", "Shrink to nothing with an anticipation", 'ZOOM_OUT', 3),
    ('TURN_IN', "Turn In", "Rotate into the current orientation about an own axis",
     'LOOP_FORWARDS', 4),
    ('TURN_OUT', "Turn Out", "Rotate away from the current orientation",
     'LOOP_BACK', 5),
    ('DROP', "Drop & Bounce", "Fall into place and bounce", 'TRIA_DOWN_BAR', 6),
    ('APPEAR', "Appear", "Hidden before the playhead, visible from it (viewport "
     "and render)", 'HIDE_OFF', 7),
    ('DISAPPEAR', "Disappear", "Visible before the playhead, hidden from it",
     'HIDE_ON', 8),
    ('SHAKE', "Shake", "Noise on the Delta transforms; fades in and out over the "
     "duration (camera shake on a camera or rig target)", 'FORCE_TURBULENCE', 9),
    ('SWING', "Swing", "Endless pendulum about an own axis; Duration = one swing "
     "back and forth", 'DRIVER_ROTATIONAL_DIFFERENCE', 10),
    ('PULSE', "Pulse", "Endless scale pulse; Duration = one beat", 'PROP_CON', 11),
)
DEFAULT_MOTION_EASE = {
    'SLIDE_IN': BUILTIN_EASE_VALUES['QUINT_OUT'],
    'SLIDE_OUT': BUILTIN_EASE_VALUES['QUINT_IN'],
    'POP_IN': BUILTIN_EASE_VALUES['OVERSHOOT'],
    'POP_OUT': BUILTIN_EASE_VALUES['ANTICIPATE'],
    'TURN_IN': BUILTIN_EASE_VALUES['CUBIC_OUT'],
    'TURN_OUT': BUILTIN_EASE_VALUES['CUBIC_IN'],
}
MOTION_NAMES = {item[0]: item[1] for item in MOTION_ITEMS}
DIRECTION_ITEMS = tuple((d, d, "") for d in ("+X", "-X", "+Y", "-Y", "+Z", "-Z"))
EASED_MOTIONS = set(DEFAULT_MOTION_EASE)
TIMED_MOTIONS = {m[0] for m in MOTION_ITEMS} - {'APPEAR', 'DISAPPEAR'}
# channels each preset owns, for its Clear button
MOTION_PATHS = {
    'SLIDE_IN': ("delta_location",), 'SLIDE_OUT': ("delta_location",),
    'DROP': ("delta_location",), 'POP_IN': ("delta_scale",),
    'POP_OUT': ("delta_scale",), 'PULSE': ("delta_scale",),
    'SHAKE': ("delta_location", "delta_rotation_euler"),
    'APPEAR': ("hide_viewport", "hide_render"),
    'DISAPPEAR': ("hide_viewport", "hide_render"),
}
DELTA_REST = {"delta_location": 0.0, "delta_rotation_euler": 0.0, "delta_scale": 1.0}


def ensure_fcurve(idb, path, index, frame):
    bag = channelbag(idb)
    fc = bag.fcurves.find(path, index=index) if bag is not None else None
    if fc is None:
        prop = idb.bl_rna.properties.get(path)
        is_array = prop is None or getattr(prop, "is_array", False)
        idb.keyframe_insert(path, index=index if is_array else -1, frame=frame)
        fc = channelbag(idb).fcurves.find(path, index=index)
    return fc


def remove_fcurve(idb, path, index):
    bag = channelbag(idb)
    fc = bag.fcurves.find(path, index=index) if bag is not None else None
    if fc is not None:
        bag.fcurves.remove(fc)
        return True
    return False


def key_values(idb, path, index, frames_values, cyclic=False):
    """Key (frame, value) pairs on one channel; returns the F-curve."""
    fc = ensure_fcurve(idb, path, index, frames_values[0][0])
    for frame, value in frames_values:
        fc.keyframe_points.insert(frame, value)
    if cyclic:
        for mod in [m for m in fc.modifiers if m.type == 'CYCLES']:
            fc.modifiers.remove(mod)
        fc.modifiers.new('CYCLES')
    fc.update()
    return fc


def key_move(idb, path, index, f0, v0, f1, v1, ease=None, interpolation=None):
    fc = key_values(idb, path, index, ((f0, v0), (f1, v1)))
    i = key_index(fc, f0)
    if i is not None and i + 1 < len(fc.keyframe_points):
        if interpolation:
            fc.keyframe_points[i].interpolation = interpolation
            fc.keyframe_points[i].easing = 'EASE_OUT'
        elif ease:
            ease_segment(fc, i, ease)
        fc.update()
    return fc


def parent_space(ob):
    """3x3 from the object's location space (parent space) to world."""
    if ob.parent is None:
        return Matrix.Identity(3)
    return (ob.parent.matrix_world @ ob.matrix_parent_inverse).to_3x3()


def world_offset_to_delta(ob, world_vec):
    return parent_space(ob).inverted_safe() @ world_vec


class BATCHANIM_OT_motion_preset(Operator):
    bl_idname = "batchanim.motion_preset"
    bl_label = "Apply Motion Preset"
    bl_description = ("Animate the selected objects from or to their current pose, "
                      "starting at the playhead")
    bl_options = {'REGISTER', 'UNDO'}

    motion: EnumProperty(name="Preset", items=MOTION_ITEMS, default='SLIDE_IN')
    duration: IntProperty(name="Duration", default=24, min=1, soft_max=500,
                          description="Length in frames (one cycle for Swing and Pulse)")
    stagger: FloatProperty(name="Stagger", default=0.0, step=100, precision=1,
                           description="Extra frames for each next object")
    order: EnumProperty(name="Order", items=ORDER_ITEMS, default='NAME')
    reverse: BoolProperty(name="Reverse", default=False)
    seed: IntProperty(name="Seed", default=0, min=0)
    use_ease: BoolProperty(
        name="Use Ease Editor Curve", default=False,
        description="Use the Ease Editor's curve instead of the preset's own ease")
    ease: FloatVectorProperty(name="Ease", size=4, default=(0.42, 0.0, 0.58, 1.0))
    direction: EnumProperty(name="Direction", items=DIRECTION_ITEMS, default='+Z',
                            description="Where it comes from (In) or goes to (Out)")
    space: EnumProperty(name="Space", default='WORLD',
                        items=(('WORLD', "World", "World axes"),
                               ('LOCAL', "Local", "The object's own axes")))
    distance: FloatProperty(name="Distance", subtype='DISTANCE', default=0.5,
                            min=0.0, soft_max=10.0)
    axis: EnumProperty(name="Axis", items=AXIS_ITEMS, default='2')
    angle: FloatProperty(name="Angle", subtype='ANGLE', default=math.radians(90.0))
    shake_channels: EnumProperty(
        name="Shake", default='LOC',
        items=(('LOC', "Location", ""), ('ROT', "Rotation", ""), ('BOTH', "Both", "")))
    shake_strength: FloatProperty(name="Strength", subtype='DISTANCE', default=0.02,
                                  min=0.0, soft_max=1.0)
    shake_rotation: FloatProperty(name="Rotation", subtype='ANGLE',
                                  default=math.radians(2.0), min=0.0)
    shake_speed: FloatProperty(name="Wiggle Length", default=6.0, min=0.1, soft_max=100.0,
                               description="Frames per wiggle; bigger is slower")
    endless: BoolProperty(name="Endless", default=False,
                          description="Shake for the whole animation, not only the duration")
    pulse_amount: FloatProperty(name="Amount", subtype='FACTOR', default=0.15,
                                min=-0.99, soft_max=1.0)

    @classmethod
    def poll(cls, context):
        return bool(context.selected_objects)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.prop(self, "motion")
        draw_motion_options(layout, self, self.motion)
        layout.prop(self, "order")
        layout.prop(self, "reverse")

    def execute(self, context):
        objects = order_objects(context, context.selected_objects, self.order,
                                self.reverse, self.seed)
        ease = tuple(self.ease) if self.use_ease else DEFAULT_MOTION_EASE.get(self.motion)
        handler = getattr(self, "do_" + self.motion.lower())
        rng = random.Random(self.seed + 7)
        start = context.scene.frame_current
        skipped = []
        for i, ob in enumerate(objects):
            f0 = start + self.stagger * i
            reason = handler(ob, f0, f0 + self.duration, ease, rng)
            if reason:
                skipped.append("%s (%s)" % (ob.name, reason))
        refresh(context)
        done = len(objects) - len(skipped)
        msg = "%s on %d object(s)" % (MOTION_NAMES[self.motion], done)
        if skipped:
            self.report({'WARNING'}, msg + "; skipped: " + ", ".join(skipped[:4])
                        + (" ..." if len(skipped) > 4 else ""))
        else:
            self.report({'INFO'}, msg)
        return {'FINISHED'} if done else {'CANCELLED'}

    # -- helpers
    def slide_vector(self, ob):
        axis = Vector([0.0, 0.0, 0.0])
        axis["XYZ".index(self.direction[1])] = 1.0 if self.direction[0] == "+" else -1.0
        if self.space == 'LOCAL':
            axis = ob.matrix_world.to_3x3().normalized() @ axis
        return world_offset_to_delta(ob, axis * self.distance)

    def move_delta(self, ob, offset, f0, f1, ease, into, interpolation=None):
        base = ob.delta_location.copy()
        tol = max(offset.length, 1e-12) * 1e-6
        for c in range(3):
            if abs(offset[c]) <= tol:
                continue
            a, b = base[c] + offset[c], base[c]
            if not into:
                a, b = b, a
            key_move(ob, "delta_location", c, f0, a, f1, b, ease, interpolation)

    # -- presets
    def do_slide_in(self, ob, f0, f1, ease, rng):
        self.move_delta(ob, self.slide_vector(ob), f0, f1, ease, into=True)

    def do_slide_out(self, ob, f0, f1, ease, rng):
        self.move_delta(ob, self.slide_vector(ob), f0, f1, ease, into=False)

    def do_drop(self, ob, f0, f1, ease, rng):
        up = world_offset_to_delta(ob, Vector((0.0, 0.0, self.distance)))
        self.move_delta(ob, up, f0, f1, None, into=True, interpolation='BOUNCE')

    def do_pop_in(self, ob, f0, f1, ease, rng):
        base = ob.delta_scale.copy()
        for c in range(3):
            key_move(ob, "delta_scale", c, f0, 0.0, f1, base[c], ease)

    def do_pop_out(self, ob, f0, f1, ease, rng):
        base = ob.delta_scale.copy()
        for c in range(3):
            key_move(ob, "delta_scale", c, f0, base[c], f1, 0.0, ease)

    def do_turn_in(self, ob, f0, f1, ease, rng):
        return self.turn(ob, f0, f1, ease, into=True)

    def do_turn_out(self, ob, f0, f1, ease, rng):
        return self.turn(ob, f0, f1, ease, into=False)

    def turn(self, ob, f0, f1, ease, into):
        axis = int(self.axis)
        reason = prepare_spin_axis(ob, axis)
        if reason:
            return reason
        base = ob.rotation_euler[axis]
        a, b = (base - self.angle, base) if into else (base, base + self.angle)
        key_move(ob, "rotation_euler", axis, f0, a, f1, b, ease)

    def do_appear(self, ob, f0, f1, ease, rng):
        self.visibility(ob, f0, hidden_before=True)

    def do_disappear(self, ob, f0, f1, ease, rng):
        self.visibility(ob, f0, hidden_before=False)

    def visibility(self, ob, f0, hidden_before):
        for path in ("hide_viewport", "hide_render"):
            fc = key_values(ob, path, 0, ((f0 - 1, float(hidden_before)),
                                          (f0, float(not hidden_before))))
            for kp in fc.keyframe_points:
                kp.interpolation = 'CONSTANT'

    def do_shake(self, ob, f0, f1, ease, rng):
        channels = []
        if self.shake_channels in {'LOC', 'BOTH'}:
            channels.append(("delta_location", self.shake_strength))
        if self.shake_channels in {'ROT', 'BOTH'}:
            if ob.rotation_mode in EULER_ORDERS:
                channels.append(("delta_rotation_euler", self.shake_rotation))
            elif self.shake_channels == 'ROT':
                return "rotation is not Euler"
        fade = max(1.0, (f1 - f0) * 0.25)
        for path, strength in channels:
            for c in range(3):
                fc = ensure_fcurve(ob, path, c, f0)
                mod = fc.modifiers.new('NOISE')
                mod.scale = self.shake_speed
                mod.strength = strength
                mod.phase = rng.uniform(1.0, 1000.0)
                if not self.endless:
                    mod.use_restricted_range = True
                    mod.frame_start = f0
                    mod.frame_end = f1
                    mod.blend_in = mod.blend_out = fade
                fc.update()

    def do_swing(self, ob, f0, f1, ease, rng):
        axis = int(self.axis)
        remove_fcurve(ob, "rotation_euler", axis)
        reason = prepare_spin_axis(ob, axis)
        if reason:
            return reason
        base = ob.rotation_euler[axis]
        period = f1 - f0
        key_values(ob, "rotation_euler", axis,
                   ((f0, base), (f0 + period * 0.25, base + self.angle),
                    (f0 + period * 0.75, base - self.angle), (f1, base)), cyclic=True)

    def do_pulse(self, ob, f0, f1, ease, rng):
        base = ob.delta_scale.copy()
        for c in range(3):
            remove_fcurve(ob, "delta_scale", c)
            key_values(ob, "delta_scale", c,
                       ((f0, base[c]), ((f0 + f1) * 0.5, base[c] * (1.0 + self.pulse_amount)),
                        (f1, base[c])), cyclic=True)


def draw_motion_options(layout, props, motion):
    """Options of one preset (props: the settings or the operator)."""
    col = layout.column()
    if motion in TIMED_MOTIONS:
        col.prop(props, "duration")
    if motion in {'SLIDE_IN', 'SLIDE_OUT'}:
        row = col.row(align=True)
        row.prop(props, "direction", expand=True)
        row = col.row(align=True)
        row.prop(props, "space", expand=True)
        col.prop(props, "distance")
    elif motion == 'DROP':
        col.prop(props, "distance", text="Height")
    elif motion in {'TURN_IN', 'TURN_OUT', 'SWING'}:
        row = col.row(align=True)
        row.prop(props, "axis", expand=True)
        col.prop(props, "angle", text="Angle" if motion != 'SWING' else "Swing Angle")
    elif motion == 'SHAKE':
        row = col.row(align=True)
        row.prop(props, "shake_channels", expand=True)
        if props.shake_channels in {'LOC', 'BOTH'}:
            col.prop(props, "shake_strength")
        if props.shake_channels in {'ROT', 'BOTH'}:
            col.prop(props, "shake_rotation")
        col.prop(props, "shake_speed")
        col.prop(props, "endless")
    elif motion == 'PULSE':
        col.prop(props, "pulse_amount")
    if motion in EASED_MOTIONS:
        col.prop(props, "use_ease", text="Use Ease Editor")
    col.prop(props, "stagger")


class BATCHANIM_OT_clear_motion(Operator):
    bl_idname = "batchanim.clear_motion"
    bl_label = "Clear Preset Animation"
    bl_description = ("Remove the animation this preset type creates from the selected "
                      "objects and reset those Delta values")
    bl_options = {'REGISTER', 'UNDO'}

    motion: EnumProperty(name="Preset", items=MOTION_ITEMS, default='SLIDE_IN')
    axis: EnumProperty(name="Axis", items=AXIS_ITEMS, default='2')

    @classmethod
    def poll(cls, context):
        return bool(context.selected_objects)

    def execute(self, context):
        if self.motion in {'TURN_IN', 'TURN_OUT', 'SWING'}:
            channels = (("rotation_euler", (int(self.axis),)),)
        else:
            channels = tuple((p, (0,) if p.startswith("hide") else (0, 1, 2))
                             for p in MOTION_PATHS[self.motion])
        count = 0
        for ob in context.selected_objects:
            for path, indices in channels:
                removed = False
                for i in indices:
                    removed |= remove_fcurve(ob, path, i)
                if not removed:
                    continue
                count += 1
                if path in DELTA_REST:
                    setattr(ob, path, (DELTA_REST[path],) * 3)
                elif path.startswith("hide"):
                    setattr(ob, path, False)
        refresh(context)
        self.report({'INFO'}, "Cleared %d channel group(s)" % count)
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# Timing

TIMING_SCOPES = (
    ('SELECTED', "Selected", "Keys of the selected objects"),
    ('ALL', "All Objects", "Keys of every object in the view layer"),
)


def timing_curves(context, scope):
    objects = context.selected_objects if scope == 'SELECTED' else context.view_layer.objects
    return [fc for curves in unique_curves(objects, 'ALL', True).values() for fc in curves]


def raw_value(fc, frame):
    """Curve value without its modifiers (no Cycles or Noise)."""
    muted = [m for m in fc.modifiers if not m.mute]
    for m in muted:
        m.mute = True
    value = fc.evaluate(frame)
    for m in muted:
        m.mute = False
    return value


def map_modifier_ranges(fc, mapping):
    for mod in fc.modifiers:
        if mod.use_restricted_range:
            start, end = mapping(mod.frame_start), mapping(mod.frame_end)
            mod.frame_start, mod.frame_end = min(start, end), max(start, end)


def dedupe_frames(fc):
    """Drop keys that ended up on the same frame as the next key."""
    pts = fc.keyframe_points
    for i in reversed(range(len(pts) - 1)):
        if abs(pts[i].co.x - pts[i + 1].co.x) < 1e-4:
            pts.remove(pts[i])


class BATCHANIM_OT_insert_time(Operator):
    bl_idname = "batchanim.insert_time"
    bl_label = "Insert Time"
    bl_description = "Push every key after the playhead later, to make room or add a pause"
    bl_options = {'REGISTER', 'UNDO'}

    frames: IntProperty(name="Frames", default=10, min=1)
    hold: BoolProperty(
        name="Hold Pose", default=True,
        description="Hold the pose at the playhead for the inserted frames. Off: the "
                    "move that crosses the playhead just gets slower")
    scope: EnumProperty(name="Affect", items=TIMING_SCOPES, default='SELECTED')
    markers: BoolProperty(name="Move Markers", default=False)
    scene_end: BoolProperty(name="Extend Scene End", default=True)

    def execute(self, context):
        scene = context.scene
        p = scene.frame_current
        n = self.frames
        eps = 1e-4
        curves = timing_curves(context, self.scope)
        for fc in curves:
            pts = fc.keyframe_points
            held = (self.hold and len(pts) >= 2
                    and pts[0].co.x < p - eps and pts[-1].co.x > p + eps)
            if held and key_index(fc, p) is None:
                pts.insert(p, raw_value(fc, p))
                fc.update()
            for kp in fc.keyframe_points:
                if kp.co.x > p + eps or (not self.hold and kp.co.x >= p - eps):
                    move_key(kp, dx=n)
            if held:
                # the key at p is duplicated at p + n; it keeps the outgoing
                # segment, the original holds (read k1 before inserting:
                # inserting invalidates key references)
                k1 = fc.keyframe_points[key_index(fc, p)]
                value, interp, easing = k1.co.y, k1.interpolation, k1.easing
                right_type = k1.handle_right_type
                right = (k1.handle_right.x + n, k1.handle_right.y)
                k1.interpolation = 'CONSTANT'
                fc.keyframe_points.insert(p + n, value)
                k2 = fc.keyframe_points[key_index(fc, p + n)]
                k2.interpolation = interp
                k2.easing = easing
                k2.handle_left_type = 'AUTO_CLAMPED'
                k2.handle_right_type = right_type
                if right_type in {'FREE', 'ALIGNED'}:
                    k2.handle_right = right
            map_modifier_ranges(fc, lambda f: f + n if f > p + eps
                                or (not self.hold and f >= p - eps) else f)
            fc.update()
        if self.markers:
            for m in scene.timeline_markers:
                if m.frame > p or (not self.hold and m.frame >= p):
                    m.frame += n
        if self.scene_end and scene.frame_end >= p:
            scene.frame_end += n
        refresh(context)
        self.report({'INFO'}, "Inserted %d frame(s) at %d on %d F-curve(s)"
                    % (n, p, len(curves)))
        return {'FINISHED'}


class BATCHANIM_OT_remove_time(Operator):
    bl_idname = "batchanim.remove_time"
    bl_label = "Remove Time"
    bl_description = ("Cut frames starting at the playhead: keys inside are deleted and "
                      "later keys move earlier")
    bl_options = {'REGISTER', 'UNDO'}

    frames: IntProperty(name="Frames", default=10, min=1)
    scope: EnumProperty(name="Affect", items=TIMING_SCOPES, default='SELECTED')
    markers: BoolProperty(name="Move Markers", default=False)
    scene_end: BoolProperty(name="Shorten Scene End", default=True)

    def execute(self, context):
        scene = context.scene
        p = scene.frame_current
        n = self.frames
        eps = 1e-4
        curves = timing_curves(context, self.scope)
        deleted = 0
        for fc in curves:
            pts = fc.keyframe_points
            for i in reversed(range(len(pts))):
                if p - eps <= pts[i].co.x < p + n - eps:
                    pts.remove(pts[i])
                    deleted += 1
            for kp in fc.keyframe_points:
                if kp.co.x >= p + n - eps:
                    move_key(kp, dx=-n)
            map_modifier_ranges(fc, lambda f: f - n if f >= p + n else min(f, p))
            fc.update()
        if self.markers:
            for m in scene.timeline_markers:
                if m.frame >= p + n:
                    m.frame -= n
                elif m.frame >= p:
                    m.frame = p
        if self.scene_end and scene.frame_end >= p + n:
            scene.frame_end -= n
        refresh(context)
        self.report({'INFO'}, "Removed frames %d-%d (%d key(s) deleted)"
                    % (p, p + n - 1, deleted))
        return {'FINISHED'}


class BATCHANIM_OT_retime(Operator):
    bl_idname = "batchanim.retime"
    bl_label = "Retime"
    bl_description = "Stretch or squeeze the animation of the selected objects"
    bl_options = {'REGISTER', 'UNDO'}

    mode: EnumProperty(name="Mode", default='LENGTH',
                       items=(('LENGTH', "To Length", "First to last key takes this long"),
                              ('SPEED', "Speed", "Play faster or slower (200% = twice "
                               "as fast)")))
    length: IntProperty(name="Length", default=48, min=1,
                        description="Frames from the first to the last key")
    speed: FloatProperty(name="Speed", subtype='PERCENTAGE', default=100.0,
                         min=1.0, soft_max=500.0)
    pivot: EnumProperty(name="Pivot", default='START',
                        items=(('START', "First Key", "The first key stays put"),
                               ('PLAYHEAD', "Playhead", "Keys scale around the playhead")))
    scope: EnumProperty(name="Affect", items=TIMING_SCOPES, default='SELECTED')
    snap: BoolProperty(name="Snap to Frames", default=True)

    def execute(self, context):
        curves = [fc for fc in timing_curves(context, self.scope) if len(fc.keyframe_points)]
        if not curves:
            self.report({'WARNING'}, "No keys to retime")
            return {'CANCELLED'}
        lo, hi = key_range(curves)
        if self.mode == 'LENGTH':
            if hi - lo < 1e-6:
                self.report({'WARNING'}, "All keys are on one frame")
                return {'CANCELLED'}
            factor = self.length / (hi - lo)
        else:
            factor = 100.0 / self.speed
        pivot = lo if self.pivot == 'START' else context.scene.frame_current

        def scale(f):
            return pivot + (f - pivot) * factor

        for fc in curves:
            for kp in fc.keyframe_points:
                for vec in (kp.co, kp.handle_left, kp.handle_right):
                    vec.x = scale(vec.x)
                if self.snap:
                    move_key(kp, dx=round(kp.co.x) - kp.co.x)
            map_modifier_ranges(fc, scale)
            fc.update()
            if self.snap:
                dedupe_frames(fc)
                fc.update()
        refresh(context)
        self.report({'INFO'}, "Retimed %d F-curve(s) by %.3gx" % (len(curves), factor))
        return {'FINISHED'}


class BATCHANIM_OT_nudge(Operator):
    bl_idname = "batchanim.nudge"
    bl_label = "Nudge Keys"
    bl_description = ("Move the selected keys by a frame. With no keys selected, move "
                      "the keys on the playhead (and the playhead with them)")
    bl_options = {'REGISTER', 'UNDO'}

    frames: IntProperty(name="Frames", default=1)
    scope: EnumProperty(name="Affect", items=TIMING_SCOPES, default='SELECTED')

    def execute(self, context):
        scene = context.scene
        p = scene.frame_current
        curves = timing_curves(context, self.scope)
        use_selection = any(kp.select_control_point for fc in curves
                            for kp in fc.keyframe_points)
        moved = blocked = 0
        for fc in curves:
            pts = list(fc.keyframe_points)
            moving = [kp for kp in pts if (kp.select_control_point if use_selection
                                           else abs(kp.co.x - p) < 1e-4)]
            if not moving:
                continue
            ids = {kp.as_pointer() for kp in moving}
            taken = {round(kp.co.x, 3) for kp in pts if kp.as_pointer() not in ids}
            for kp in moving:
                if round(kp.co.x + self.frames, 3) in taken:
                    blocked += 1
                else:
                    move_key(kp, dx=self.frames)
                    moved += 1
            fc.update()
        if not use_selection and moved:
            scene.frame_current = p + self.frames
        refresh(context)
        what = "selected" if use_selection else "playhead"
        if blocked:
            self.report({'WARNING'}, "Moved %d %s key(s); %d blocked by a key already "
                        "on the target frame" % (moved, what, blocked))
        else:
            self.report({'INFO'}, "Moved %d %s key(s)" % (moved, what))
        return {'FINISHED'}


class BATCHANIM_OT_snap_keys(Operator):
    bl_idname = "batchanim.snap_keys"
    bl_label = "Snap Keys to Frames"
    bl_description = "Round every key of the selected objects to a whole frame"
    bl_options = {'REGISTER', 'UNDO'}

    scope: EnumProperty(name="Affect", items=TIMING_SCOPES, default='SELECTED')

    def execute(self, context):
        count = 0
        for fc in timing_curves(context, self.scope):
            changed = False
            for kp in fc.keyframe_points:
                dx = round(kp.co.x) - kp.co.x
                if abs(dx) > 1e-6:
                    move_key(kp, dx=dx)
                    changed = True
                    count += 1
            if changed:
                fc.update()
                dedupe_frames(fc)
                fc.update()
        refresh(context)
        self.report({'INFO'}, "Snapped %d key(s)" % count)
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# Utilities

class BATCHANIM_OT_select_animated(Operator):
    bl_idname = "batchanim.select_animated"
    bl_label = "Select Animated"
    bl_description = "Select every visible object that has keyframes (its own, its data's or its materials')"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        layer = context.view_layer
        found = []
        for ob in layer.objects:
            if not ob.visible_get():
                continue
            animated = bool(object_fcurves(ob, 'ALL', True))
            ob.select_set(animated)
            if animated:
                found.append(ob)
        if found and layer.objects.active not in found:
            layer.objects.active = found[0]
        self.report({'INFO'}, "Selected %d animated object(s)" % len(found))
        return {'FINISHED'}


class BATCHANIM_OT_range_from_selected(Operator):
    bl_idname = "batchanim.range_from_selected"
    bl_label = "Frame Range from Selected"
    bl_description = "Set the scene start/end to the first and last key of the selected objects"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return bool(context.selected_objects)

    def execute(self, context):
        curves = [fc for ob in context.selected_objects
                  for _idb, fc in object_fcurves(ob, 'ALL', True) if len(fc.keyframe_points)]
        if not curves:
            self.report({'WARNING'}, "No keys on the selected objects")
            return {'CANCELLED'}
        lo, hi = key_range(curves)
        scene = context.scene
        first = math.floor(lo + 1e-4)
        scene.frame_start = max(first, 0)
        scene.frame_end = max(math.ceil(hi - 1e-4), scene.frame_start)
        msg = "Frame range %d - %d" % (scene.frame_start, scene.frame_end)
        if first < 0:
            self.report({'WARNING'}, msg + " (keys start at frame %d; the scene "
                        "range can't start below 0)" % first)
        else:
            self.report({'INFO'}, msg)
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# UI

class BATCHANIM_MotionSettings(PropertyGroup):
    """Panel copy of the motion preset options (same names as the operator)."""
    motion: EnumProperty(name="Preset", items=MOTION_ITEMS, default='SLIDE_IN')
    duration: IntProperty(name="Duration", default=24, min=1, soft_max=500,
                          description="Length in frames (one cycle for Swing and Pulse)")
    stagger: FloatProperty(name="Stagger", default=0.0, step=100, precision=1,
                           description="Extra frames for each next object (order as "
                                       "in Offset / Stagger)")
    use_ease: BoolProperty(
        name="Use Ease Editor Curve", default=False,
        description="Use the Ease Editor's curve instead of the preset's own ease")
    direction: EnumProperty(name="Direction", items=DIRECTION_ITEMS, default='+Z',
                            description="Where it comes from (In) or goes to (Out)")
    space: EnumProperty(name="Space", default='WORLD',
                        items=(('WORLD', "World", "World axes"),
                               ('LOCAL', "Local", "The object's own axes")))
    distance: FloatProperty(name="Distance", subtype='DISTANCE', default=0.5,
                            min=0.0, soft_max=10.0)
    axis: EnumProperty(name="Axis", items=AXIS_ITEMS, default='2')
    angle: FloatProperty(name="Angle", subtype='ANGLE', default=math.radians(90.0))
    shake_channels: EnumProperty(
        name="Shake", default='LOC',
        items=(('LOC', "Loc", "Shake the location"), ('ROT', "Rot", "Shake the rotation"),
               ('BOTH', "Both", "Shake location and rotation")))
    shake_strength: FloatProperty(name="Strength", subtype='DISTANCE', default=0.02,
                                  min=0.0, soft_max=1.0)
    shake_rotation: FloatProperty(name="Rotation", subtype='ANGLE',
                                  default=math.radians(2.0), min=0.0)
    shake_speed: FloatProperty(name="Wiggle Length", default=6.0, min=0.1, soft_max=100.0,
                               description="Frames per wiggle; bigger is slower")
    endless: BoolProperty(name="Endless", default=False,
                          description="Shake for the whole animation, not only the duration")
    pulse_amount: FloatProperty(name="Amount", subtype='FACTOR', default=0.15,
                                min=-0.99, soft_max=1.0)


class BATCHANIM_Settings(PropertyGroup):
    ease_preset: EnumProperty(name="Ease Preset", items=ease_items, default=1,
                              update=on_ease_preset)
    ease: FloatVectorProperty(
        name="Ease", size=4, default=BUILTIN_EASE_VALUES['SMOOTH'],
        min=-5.0, max=5.0, soft_min=-1.0, soft_max=2.0, step=1, precision=2,
        description="cubic-bezier(x1, y1, x2, y2): the two handles of the ease curve "
                    "in a 0-1 box (time across, value up)")
    ease_target: EnumProperty(name="Apply To", items=EASE_TARGETS, default='SELECTED')
    ease_live: BoolProperty(
        name="Live", default=True,
        description="Edit Curve updates the target keys while you drag")
    motion_opts: PointerProperty(type=BATCHANIM_MotionSettings)

    timing_scope: EnumProperty(name="Affect", items=TIMING_SCOPES, default='SELECTED')
    time_frames: IntProperty(name="Frames", default=10, min=1,
                             description="Frames to insert or remove at the playhead")
    time_hold: BoolProperty(
        name="Hold Pose", default=True,
        description="Insert Time holds the pose at the playhead. Off: the move that "
                    "crosses the playhead just gets slower")
    retime_mode: EnumProperty(
        name="Retime", default='LENGTH',
        items=(('LENGTH', "To Length", "First to last key takes this long"),
               ('SPEED', "Speed", "Play faster or slower (200% = twice as fast)")))
    retime_length: IntProperty(name="Length", default=48, min=1,
                               description="Frames from the first to the last key")
    retime_speed: FloatProperty(name="Speed", subtype='PERCENTAGE', default=100.0,
                                min=1.0, soft_max=500.0)

    cycle_mode: EnumProperty(name="Mode", items=CYCLE_MODES, default='REPEAT')
    loop_range: EnumProperty(name="Loop Length", items=RANGE_ITEMS, default='SELECTION')
    channels: EnumProperty(name="Channels", items=CHANNEL_ITEMS, default='ALL')
    include_data: BoolProperty(
        name="Include Data & Materials", default=False,
        description="Also loop the animation of the objects' data (e.g. camera "
                    "lens), shape keys and materials")

    order: EnumProperty(name="Order", items=ORDER_ITEMS, default='NAME')
    reverse: BoolProperty(name="Reverse", default=False)
    first: FloatProperty(name="First Offset", default=0.0, step=100, precision=1)
    step: FloatProperty(name="Step", default=5.0, step=100, precision=1)
    seed: IntProperty(name="Seed", default=0, min=0)

    axis: EnumProperty(name="Axis", items=AXIS_ITEMS, default='2')
    direction: EnumProperty(
        name="Direction", default='POS',
        items=(('POS', "+", "Counter-clockwise looking down the axis (right-hand rule)"),
               ('NEG', "-", "Clockwise looking down the axis")))
    speed_mode: EnumProperty(
        name="Speed", default='RPM',
        items=(('RPM', "RPM", "Revolutions per minute at the scene frame rate"),
               ('TURNS', "Turns", "Whole turns over the scene frame range, "
                                  "for a seamless loop")))
    rpm: FloatProperty(name="RPM", default=30.0, min=0.001, soft_max=3000.0)
    turns: FloatProperty(name="Turns in Range", default=1.0, min=0.001, soft_max=100.0)


class BATCHANIM_PT_base:
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Anim Tools"


class BATCHANIM_PT_main(BATCHANIM_PT_base, Panel):
    bl_idname = "BATCHANIM_PT_main"
    bl_label = "Batch Animation"

    def draw(self, context):
        layout = self.layout
        selected = context.selected_objects
        animated = sum(1 for ob in selected if has_animation(ob))
        row = layout.row()
        row.label(text="%d selected, %d animated" % (len(selected), animated),
                  icon='OBJECT_DATA')
        row = layout.row(align=True)
        row.operator("batchanim.select_animated", icon='RESTRICT_SELECT_OFF')
        row.operator("batchanim.range_from_selected", text="Frame Range",
                     icon='PREVIEW_RANGE')


class BATCHANIM_PT_ease(BATCHANIM_PT_base, Panel):
    bl_label = "Ease Editor"
    bl_parent_id = "BATCHANIM_PT_main"
    bl_order = 0

    def draw(self, context):
        s = context.scene.batch_anim
        layout = self.layout

        row = layout.row()
        row.alignment = 'CENTER'
        row.template_icon(icon_value=live_preview_icon(s), scale=7.0)
        row = layout.row(align=True)
        row.scale_y = 1.3
        row.operator("batchanim.edit_ease", text="Edit Curve (drag handles)",
                     icon='MOUSE_LMB_DRAG', depress=_editor is not None)
        row.prop(s, "ease_live", text="", icon='PLAY' if s.ease_live else 'PAUSE')

        row = layout.row(align=True)
        row.template_icon_view(s, "ease_preset", show_labels=True, scale=2.0,
                               scale_popup=4.5)
        col = row.column(align=True)
        preset = ease_values(s.ease_preset)
        name = next((item[1] for item in _ease_items if item[0] == s.ease_preset), "")
        modified = preset is None or any(abs(a - b) > 1e-3 for a, b in zip(preset, s.ease))
        col.label(text=name + (" (edited)" if modified else ""))
        sub = col.row(align=True)
        sub.operator("batchanim.save_ease", text="Save", icon='ADD')
        sub.operator("batchanim.delete_ease", text="", icon='TRASH')

        split = layout.split(factor=0.22, align=True)
        labels = split.column(align=True)
        labels.label(text="")
        labels.label(text="Out")
        labels.label(text="In")
        times = split.column(align=True)
        times.label(text="Time")
        times.prop(s, "ease", index=0, text="")
        times.prop(s, "ease", index=2, text="")
        values = split.column(align=True)
        values.label(text="Value")
        values.prop(s, "ease", index=1, text="")
        values.prop(s, "ease", index=3, text="")

        layout.prop(s, "ease_target", expand=True)
        row = layout.row()
        row.scale_y = 1.4
        op = row.operator("batchanim.apply_ease", icon='IPO_EASE_IN_OUT')
        op.ease = s.ease
        op.target = s.ease_target

        grid = layout.grid_flow(columns=5, even_columns=True, align=True)
        for interp, icon in (('CONSTANT', 'IPO_CONSTANT'), ('LINEAR', 'IPO_LINEAR'),
                             ('BEZIER', 'IPO_BEZIER'), ('BOUNCE', 'IPO_BOUNCE'),
                             ('ELASTIC', 'IPO_ELASTIC')):
            op = grid.operator("batchanim.set_interpolation", text="", icon=icon)
            op.interpolation = interp
            op.target = s.ease_target


class BATCHANIM_PT_motion(BATCHANIM_PT_base, Panel):
    bl_label = "Motion Presets"
    bl_parent_id = "BATCHANIM_PT_main"
    bl_order = 1

    def draw(self, context):
        s = context.scene.batch_anim
        m = s.motion_opts
        layout = self.layout
        grid = layout.grid_flow(columns=2, even_columns=True, align=True)
        grid.prop(m, "motion", expand=True)

        col = layout.column()
        col.use_property_split = True
        col.use_property_decorate = False
        draw_motion_options(col, m, m.motion)
        if m.stagger:
            row = col.row(align=True)
            row.prop(s, "order")
            row.prop(s, "reverse", text="", icon='ARROW_LEFTRIGHT')

        row = layout.row(align=True)
        row.scale_y = 1.4
        op = row.operator("batchanim.motion_preset", text="Apply Preset",
                          icon='PLAY')
        for key in BATCHANIM_MotionSettings.__annotations__:
            setattr(op, key, getattr(m, key))
        op.ease = s.ease
        op.order = s.order
        op.reverse = s.reverse
        op.seed = s.seed
        op = row.operator("batchanim.clear_motion", text="", icon='TRASH')
        op.motion = m.motion
        op.axis = m.axis


class BATCHANIM_PT_timing(BATCHANIM_PT_base, Panel):
    bl_label = "Timing"
    bl_parent_id = "BATCHANIM_PT_main"
    bl_order = 2

    def draw(self, context):
        s = context.scene.batch_anim
        layout = self.layout
        layout.prop(s, "timing_scope", expand=True)

        box = layout.box()
        row = box.row(align=True)
        row.prop(s, "time_frames")
        row.prop(s, "time_hold", toggle=True)
        row = box.row(align=True)
        op = row.operator("batchanim.insert_time", text="Insert", icon='ADD')
        op.frames = s.time_frames
        op.hold = s.time_hold
        op.scope = s.timing_scope
        op = row.operator("batchanim.remove_time", text="Remove", icon='REMOVE')
        op.frames = s.time_frames
        op.scope = s.timing_scope

        box = layout.box()
        row = box.row(align=True)
        row.prop(s, "retime_mode", expand=True)
        row = box.row(align=True)
        row.prop(s, "retime_length" if s.retime_mode == 'LENGTH' else "retime_speed",
                 text="")
        op = row.operator("batchanim.retime", text="Retime", icon='TIME')
        op.mode = s.retime_mode
        op.length = s.retime_length
        op.speed = s.retime_speed
        op.scope = s.timing_scope

        row = layout.row(align=True)
        op = row.operator("batchanim.nudge", text="-1", icon='TRIA_LEFT')
        op.frames = -1
        op.scope = s.timing_scope
        op = row.operator("batchanim.nudge", text="+1", icon='TRIA_RIGHT')
        op.frames = 1
        op.scope = s.timing_scope
        op = row.operator("batchanim.snap_keys", text="Snap", icon='SNAP_ON')
        op.scope = s.timing_scope


class BATCHANIM_PT_loop(BATCHANIM_PT_base, Panel):
    bl_label = "Loop"
    bl_parent_id = "BATCHANIM_PT_main"
    bl_order = 3

    def draw(self, context):
        s = context.scene.batch_anim
        layout = self.layout
        col = layout.column()
        col.use_property_split = True
        col.use_property_decorate = False
        col.prop(s, "cycle_mode")
        col.prop(s, "loop_range")
        col.prop(s, "channels")
        sub = col.column()
        sub.active = s.channels == 'ALL'
        sub.prop(s, "include_data", text="Data & Materials")

        row = layout.row(align=True)
        row.scale_y = 1.3
        op = row.operator("batchanim.make_cyclic", icon='FILE_REFRESH')
        op.mode = s.cycle_mode
        op.loop_range = s.loop_range
        op.channels = s.channels
        op.include_data = s.include_data
        op = row.operator("batchanim.remove_cycles", text="Remove", icon='X')
        op.channels = s.channels
        op.include_data = s.include_data
        op = layout.operator("batchanim.close_loop", icon='LOOP_BACK')
        op.channels = s.channels
        op.include_data = s.include_data


class BATCHANIM_PT_offset(BATCHANIM_PT_base, Panel):
    bl_label = "Offset / Stagger"
    bl_parent_id = "BATCHANIM_PT_main"
    bl_order = 4
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        s = context.scene.batch_anim
        layout = self.layout
        col = layout.column()
        col.use_property_split = True
        col.use_property_decorate = False
        row = col.row(align=True)
        row.prop(s, "order")
        row.prop(s, "reverse", text="", icon='ARROW_LEFTRIGHT')
        if s.order == 'RANDOM':
            col.prop(s, "seed")
        col.prop(s, "first")
        col.prop(s, "step")

        op = layout.operator("batchanim.offset", text="Apply Offset", icon='NLA_PUSHDOWN')
        op.order = s.order
        op.reverse = s.reverse
        op.first = s.first
        op.step = s.step
        op.seed = s.seed


class BATCHANIM_PT_spin(BATCHANIM_PT_base, Panel):
    bl_label = "Spin"
    bl_parent_id = "BATCHANIM_PT_main"
    bl_order = 5
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        s = context.scene.batch_anim
        scene = context.scene
        layout = self.layout
        col = layout.column()
        col.use_property_split = True
        col.use_property_decorate = False
        row = col.row(align=True)
        row.prop(s, "axis", expand=True)
        row = col.row(align=True)
        row.prop(s, "direction", expand=True)
        row = col.row(align=True)
        row.prop(s, "speed_mode", expand=True)
        col.prop(s, "rpm" if s.speed_mode == 'RPM' else "turns")
        period = frames_per_turn(scene, s.speed_mode, s.rpm, s.turns)
        row = col.row()
        row.alignment = 'RIGHT'
        row.label(text="%.4g frames per turn" % period)

        row = layout.row(align=True)
        row.scale_y = 1.3
        op = row.operator("batchanim.spin", icon='DRIVER_ROTATIONAL_DIFFERENCE')
        op.axis = s.axis
        op.direction = s.direction
        op.speed_mode = s.speed_mode
        op.rpm = s.rpm
        op.turns = s.turns
        row.operator("batchanim.clear_spin", text="Clear", icon='X').axis = s.axis


def draw_object_animation_menu(self, context):
    layout = self.layout
    layout.separator()
    layout.operator("batchanim.make_cyclic", icon='FILE_REFRESH')
    layout.operator("batchanim.remove_cycles")


classes = (
    BATCHANIM_MotionSettings,
    BATCHANIM_Settings,
    BATCHANIM_OT_apply_ease,
    BATCHANIM_OT_edit_ease,
    BATCHANIM_OT_set_interpolation,
    BATCHANIM_OT_save_ease,
    BATCHANIM_OT_delete_ease,
    BATCHANIM_OT_motion_preset,
    BATCHANIM_OT_clear_motion,
    BATCHANIM_OT_insert_time,
    BATCHANIM_OT_remove_time,
    BATCHANIM_OT_retime,
    BATCHANIM_OT_nudge,
    BATCHANIM_OT_snap_keys,
    BATCHANIM_OT_make_cyclic,
    BATCHANIM_OT_remove_cycles,
    BATCHANIM_OT_close_loop,
    BATCHANIM_OT_offset,
    BATCHANIM_OT_spin,
    BATCHANIM_OT_clear_spin,
    BATCHANIM_OT_select_animated,
    BATCHANIM_OT_range_from_selected,
    BATCHANIM_PT_main,
    BATCHANIM_PT_ease,
    BATCHANIM_PT_motion,
    BATCHANIM_PT_timing,
    BATCHANIM_PT_loop,
    BATCHANIM_PT_offset,
    BATCHANIM_PT_spin,
)


def register():
    global _previews
    _previews = bpy.utils.previews.new()
    rebuild_ease_items(render=False)
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.batch_anim = PointerProperty(type=BATCHANIM_Settings)
    bpy.types.VIEW3D_MT_object_animation.append(draw_object_animation_menu)


def unregister():
    global _previews, _editor
    if _editor is not None and _editor.handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_editor.handler, 'WINDOW')
    _editor = None
    bpy.types.VIEW3D_MT_object_animation.remove(draw_object_animation_menu)
    del bpy.types.Scene.batch_anim
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    _ease_items.clear()
    _live["values"] = None
    if _previews is not None:
        bpy.utils.previews.remove(_previews)
        _previews = None


if __name__ == "__main__":
    register()
