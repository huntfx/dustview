"""DustView control panel: the box of controls on the right of the map.

Everything here calls the same App actions as the keyboard shortcuts (shown in brackets), and `sync()`
(called every frame) copies the App's state back into the widgets, so keys and panel never disagree.
Layout: what is shown (live game or the Python model) and the live / takeover buttons always at the top,
then tabs: Map (pick a level, then one of its saves or New, all profiles), Model (pause, step, speed,
villages), Script (what the level script is doing: running / upcoming events, conditions, preview graphs;
tools/dustview_script.py), Edit (paint water / lava / sand / rock with the game's own modifiers, model mode), View (views
incl. the engine-texture dropdown, overlays, display), Slice (pick two points on the map for a side-on
cross-section in its own window: rock, sand, water / lava, air; tools/dustslice.py), Fun (toys that are not
the game's behaviour, model mode: custom sea level, whole-map buttons: remove water / lava / sand / plants, swap
water and lava, set everything on fire).
"""
import math, os, sys
import tkinter as tk
from tkinter import ttk, filedialog
import level_names
import engine_textures

VIEW_LABELS = (('natural', 'Natural'), ('height', 'Height'), ('water depth', 'Water depth'),
               ('lava temperature', 'Lava temperature'), ('sediment', 'Sediment'), ('flow speed', 'Flow speed'),
               ('unexplained changes', 'Unexplained changes (live)'), ('engine texture', 'Engine texture:'))
TOOL_LABELS = (('inspect', 'View (drag pans, wheel zooms; click a totem: village on / off)'),
               ('sphere', 'Sphere (the game\'s pick up / drop)'), ('water', 'Water'),
               ('sand', 'Sand (soft ground)'), ('rock', 'Rock (hard ground)'), ('lava', 'Lava'),
               ('spring', 'Spring (water source)'), ('drain', 'Water drain'), ('vent', 'Lava vent'), ('lava drain', 'Lava drain'),
               ('totem', 'Totem (left places one with a village, right removes, middle: village on / off)'))
EMPTY_MAP = 'New (the level as shipped, no villages)'
SPEED_LABELS = ((1, '1x'), (2, '2x'), (4, '4x'), (0, 'max'))
SEA_LEVEL_MAX = 100                                  # Fun tab slider top (story levels' sea ~30-45, ground up to ~70-80)


class ControlPanel:
    def __init__(self, root, app, dv):
        self.dv, self.app, self.root = dv, app, root
        f = self.frame = ttk.Frame(root, padding=(6, 4))
        self._totem_key = None
        self._shown_src = None

        # ---- source
        box = self._section('Showing')
        self.source_text = tk.StringVar()
        ttk.Label(box, textvariable=self.source_text, wraplength=240, justify='left').pack(fill='x')
        row = ttk.Frame(box); row.pack(fill='x', pady=(4, 0))
        self._button(row, 'Live game (L)', app.connect_live).pack(side='left')
        self.takeover_btn = self._button(row, 'Continue in model (M)', app.take_over)
        self.takeover_btn.pack(side='left', padx=(4, 0))
        row = ttk.Frame(box); row.pack(fill='x', pady=(4, 0))
        self.compare_btn = self._button(row, 'Compare with model (C)', app.compare)
        self.compare_btn.pack(side='left')
        self.show_btn = self._button(row, 'Next: model (G)', app.toggle_compare_show)
        self.show_btn.pack(side='left', padx=(4, 0))

        # ---- tabs: Map / Model / View
        self.tabs = ttk.Notebook(f, takefocus=False)
        self.tabs.pack(fill='both', expand=True)
        tab_map, tab_model, tab_script, tab_edit, tab_view, tab_slice, tab_fun = (
            self._tab(t) for t in ('Map', 'Model', 'Script', 'Edit', 'View', 'Slice', 'Fun'))
        self.tab_script = tab_script
        import dustview_script
        self.script = dustview_script.ScriptTab(tab_script, app)
        self.tab_slice = tab_slice
        self.tabs.bind('<<NotebookTabChanged>>', lambda e: self._tab_changed())

        # ---- map: pick a level, then its empty map or one of its saves
        box = self._section('Map', tab_map)
        self.levels = dv.level_names()
        self.saves = dv.player_saves()
        self.level_labels = {}                       # shown text -> file name
        for n in self.levels:
            self.level_labels[level_names.label(n)] = n
        row = ttk.Frame(box); row.pack(fill='x')
        ttk.Label(row, text='Level:').pack(side='left')
        self.level = tk.StringVar(value=self._level_label(self._default_level()))
        self._combo(row, self.level, list(self.level_labels), self._show_saves, width=32).pack(side='left', padx=(4, 0), fill='x', expand=True)
        ttk.Label(box, text='Saves').pack(anchor='w', pady=(8, 0))
        self.save_list = tk.Listbox(box, height=7, activestyle='none', exportselection=False, takefocus=0)
        self.save_list.pack(fill='x')
        self.save_list.bind('<Double-Button-1>', lambda e: self._load_selected())
        self.save_list.bind('<<ListboxSelect>>', lambda e: self.root.focus_set())
        row = ttk.Frame(box); row.pack(fill='x', pady=(4, 0))
        self._button(row, 'Load', self._load_selected).pack(side='left')
        self._button(row, 'Open file...', self._open_file).pack(side='left', padx=(4, 0))
        ttk.Label(box, text="Saves of the chosen level from every profile, newest at the top; New = the level as shipped (double-click loads). A save "
                            "is the map as it was left (terrain, water, lava, villages); sources and the level script "
                            "come from the level file, and the script starts again from 0 s.",
                  wraplength=250, foreground='#666').pack(fill='x', pady=(4, 0))
        self.shown_saves = []
        self._show_saves()

        # ---- model
        box = self.model_box = self._section('Run', tab_model)
        row = ttk.Frame(box); row.pack(fill='x')
        self.pause_btn = self._button(row, 'Pause (Space)', app.toggle_pause)
        self.pause_btn.pack(side='left')
        self.step_btn = self._button(row, 'Step (N)', app.step_model)
        self.step_btn.pack(side='left', padx=(4, 0))
        row = ttk.Frame(box); row.pack(fill='x', pady=(4, 0))
        ttk.Label(row, text='Speed (T):').pack(side='left')
        self.speed = tk.IntVar(value=1)
        self.speed_btns = [self._radio(row, text, self.speed, val, lambda: app.set_speed(self.speed.get()))
                           for val, text in SPEED_LABELS]
        for b in self.speed_btns:
            b.pack(side='left', padx=(4, 0))
        dustview = sys.modules['__main__'] if hasattr(sys.modules['__main__'], 'VEGETATION_STEP') else __import__('dustview')
        box = self._section('Simulation', tab_model)
        self.step_vars = {}
        gpu_why = dustview.gpu_status()          # '' when the GPU water step can run
        for attr, label, choices in (('FLUID_STEP', 'Water / lava / sand', ('off', 'game', 'model', 'gpu')),
                                     ('SOURCE_STEP', 'Sources / repels', ('off', 'game', 'model')),
                                     ('WAVE_STEP', 'Waves / tide', ('off', 'model')),
                                     ('TERRAFORM_STEP', 'Terraforming', ('off', 'game', 'model')),
                                     ('VEGETATION_STEP', 'Vegetation / fire', ('off', 'game', 'model', 'gpu')),
                                     ('CREATURE_STEP', 'Creatures', ('off', 'model')),
                                     ('VILLAGE_STEP', 'Village damage', ('off', 'model'))):
            row = ttk.Frame(box); row.pack(fill='x', pady=(2, 0))
            ttk.Label(row, text=label, width=17).pack(side='left')
            var = self.step_vars[attr] = tk.StringVar(value=getattr(dustview, attr))
            names = {'off': 'Disabled', 'game': 'Game', 'model': 'Model', 'gpu': 'GPU'}
            if attr in ('FLUID_STEP', 'VEGETATION_STEP'):
                names['model'] = 'CPU'
            for val in choices:
                rb = self._radio(row, names[val], var, val,
                                 lambda a=attr, v=var: (setattr(dustview, a, v.get()), app.step_changed(a)))
                if val == 'gpu' and gpu_why:
                    rb.state(['disabled'])
                rb.pack(side='left', padx=(4, 0))
        ttk.Label(box, text="Game = the game's own simulation code, run in a helper program (matches the game "
                            "exactly). Model / CPU / GPU = DustView's re-implementation. Compare mode (C) follows the Water / lava / "
                            "sand and Vegetation / fire choices too (changing one re-syncs it): Game there shows only what "
                            "happens outside the simulation step, Model also shows where DustView's step drifts from the "
                            "game's. Water / lava / sand: CPU and GPU are both DustView's model; GPU runs it on the "
                            "graphics card (same rules, tiny rounding differences that grow over time; "
                            + ("greyed out: " + gpu_why if gpu_why else "needs an NVIDIA card") + "). Vegetation / fire: GPU gives exactly "
                            "the CPU's result. Water, lava and sand are one step in "
                            "the game, so they share one choice. Sources / repels = springs, lava vents, drains "
                            "and village repels. Waves / tide = the level script's edge waves and sea level "
                            "(Disabled keeps the current level). Terraforming = the script's TerraForming "
                            "events (ground raised / lowered by a brush over time, e.g. Story 1's sea swell); "
                            "its Model is approximate (brush texture sampling not exact). Creatures = worms and planters "
                            "(pink / green dots): they arrive when the level script spawns them (once enough plant cover has "
                            "grown) or come with a save / the live game, dig sand and clear plants (worms) or plant "
                            "(planters), breed up to 10 in all and die after 500 s, in deep water, lava or fire; among dense "
                            "trees they rage (orange: a spiral run, no digging); worms flee wanderers within 7 units "
                            "(yellow) and remove any they dig next to; their "
                            "paths are random, so they match the game only on average. Disabled freezes them in place. "
                            "Creatures also covers each village's 3 wanderers (white dots), the villagers who "
                            "turn plants into type 5 once the level script allows it (approximate walks). "
                            "Painting works whatever is chosen.",
                  wraplength=250, foreground='#666').pack(fill='x', pady=(4, 0))
        box = self._section('Villages (or click a totem on the map)', tab_model)
        self.totem_frame = ttk.Frame(box); self.totem_frame.pack(fill='x')
        self.totem_vars = []

        # ---- edit (model mode): tool, brush size, strength
        box = self._section('Tool', tab_edit)
        self.tool = tk.StringVar(value=app.tool)
        for tool, text in TOOL_LABELS:
            self._radio(box, text, self.tool, tool, lambda: app.set_tool(self.tool.get())).pack(anchor='w')
        ttk.Label(box, text='Water / sand / rock / lava: left button adds, middle smooths, right removes, wheel = brush size. '
                            'Springs, drains, vents: left click places one, right click removes the nearest source '
                            '(placed or the level\'s own; ringed white), middle click switches it off / on, wheel = its radius. '
                            'Ctrl + left-drag pans, Ctrl + wheel zooms.', wraplength=250,
                  foreground='#666').pack(fill='x', pady=(4, 0))
        box = self.sphere_box = self._section('Sphere (the game\'s rules)', tab_edit)
        self.sphere_box.pack_forget()            # shown instead of the brush while the sphere tool is picked
        self.sphere_text = tk.StringVar()
        ttk.Label(box, textvariable=self.sphere_text, wraplength=240, justify='left').pack(fill='x')
        self.sphere_ramp = tk.BooleanVar(value=app.sphere.ramp)
        self._check(box, 'Mouse ramp (strength rises 0.1 per frame)', self.sphere_ramp,
                    lambda: setattr(app.sphere, 'ramp', self.sphere_ramp.get())).pack(anchor='w', pady=(4, 0))
        self._button(box, 'Empty the sphere', app.empty_sphere).pack(anchor='w', pady=(4, 0))
        ttk.Label(box, text='Hold left to pick up, hold right to drop, middle click drops everything at once. '
                            'The cursor shows the sphere as a ball textured with what it holds (the game\'s water, lava and '
                            'sand textures), growing as it fills; a small glass ball when empty. '
                            'What is picked up is chosen as in the game: lava within 5 cells beats water within 8; '
                            'sand within 6 only when the cell under the cursor is dry. The sphere holds one material, '
                            'up to 1,100 water or sand or 2,200 lava. Per frame each cell of a disc gives or gets '
                            'rate x strength x frame time (water 10, lava 22, sand 16 per second); the disc '
                            'grows with strength too. With a mouse the game ramps strength from 0.1 to 1 over the '
                            'first 10 frames; off = full strength at once (a pad trigger pressed fully). Dropped '
                            'lava lands at 120 whatever its heat; sand from grassland replants its most common plant. '
                            'Not modelled: villagers, trees and items under the cursor, Breath powers, Amplify.',
                  wraplength=250, foreground='#666').pack(fill='x', pady=(4, 0))
        box = self.brush_box = self._section('Brush (water, sand, rock, lava)', tab_edit)
        self.brush_radius = tk.IntVar(value=app.brush_radius)
        self.brush_strength = tk.DoubleVar(value=app.brush_strength)
        self.vent_temperature = tk.DoubleVar(value=app.vent_temperature * 8)   # shown x 8
        self.lava_choice = tk.StringVar(value=self._lava_key(app.lava_temperature))
        self.radius_text, self.strength_text = tk.StringVar(), tk.StringVar()
        for label, var, text, lo, hi, cmd in (
                ('Size ([ ])', self.brush_radius, self.radius_text, dv.BRUSH_MIN, dv.BRUSH_MAX,
                 lambda v: app.set_brush(radius=round(float(v)))),
                ('Strength', self.brush_strength, self.strength_text, 1, 60,
                 lambda v: app.set_brush(strength=round(float(v), 1)))):
            row = ttk.Frame(box); row.pack(fill='x', pady=(2, 0))
            ttk.Label(row, text=label, width=10).pack(side='left')
            ttk.Scale(row, from_=lo, to=hi, variable=var, command=cmd, takefocus=False).pack(side='left', fill='x', expand=True)
            ttk.Label(row, textvariable=text, width=7).pack(side='left')
        self.game_smooth = tk.BooleanVar(value=getattr(app, 'game_smooth', True))
        self._check(box, 'Sand / rock smoothing by the game\'s rule', self.game_smooth,
                    lambda: setattr(app, 'game_smooth', self.game_smooth.get())).pack(anchor='w', pady=(4, 0))
        ttk.Label(box, text='The built-in editor\'s smoothing: each cell moves towards the mean of itself and its 4 '
                            'neighbours, cell by cell, so it evens out slowly. Rock keeps its sand; sand only fills '
                            'or thins and never cuts into rock. Off: DustView\'s own, over a 5 x 5 square (faster).',
                  wraplength=250, foreground='#666').pack(fill='x')
        ttk.Label(box, text='Lava heat (as in the game):').pack(anchor='w', pady=(4, 0))
        for key, text, temp in dv.LAVA_BRUSH_TEMPERATURES:
            self._radio(box, text, self.lava_choice, key,
                        lambda t=temp: app.set_brush(temperature=t)).pack(anchor='w', padx=(10, 0))
        ttk.Label(box, text='Size = radius in cells. Strength = height added or removed per cell per second '
                            '(a spring adds ~25); for smoothing, how fast (10: halfway to the local average in 0.2 s). Lava heat (x 8, '
                            'as the built-in editor): it hardens at 100; the lava power places 300, lava picked up and '
                            'dropped by hand always lands at 120, a vent\'s fresh lava is 2040. The game\'s own rules: water on lava cools it to rock, lava '
                            'on water boils it off and hardens; sand and rock raise the ground. The fixed '
                            'border band is not edited.',
                  wraplength=250, foreground='#666').pack(fill='x', pady=(4, 0))
        box = self.source_box = self._section('New source (spring, drain, lava vent / drain)', tab_edit)
        self.source_box.pack_forget()            # shown instead of the brush while a source tool is picked
        self.emitter_rate = tk.DoubleVar(value=app.emitter_rate)
        self.emitter_radius = tk.DoubleVar(value=app.emitter_radius)
        self.emitter_sediment = tk.DoubleVar(value=app.emitter_sediment)
        self.erate_text, self.eradius_text, self.esed_text = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.etemp_text = tk.StringVar()
        for label, var, text, lo, hi, cmd in (
                ('Lava heat', self.vent_temperature, self.etemp_text, 100, 2040,
                 lambda v: app.set_emitter(temperature=round(float(v)) / 8)),
                ('Rate', self.emitter_rate, self.erate_text, 0.05, 3.0,
                 lambda v: app.set_emitter(rate=round(float(v), 2))),
                ('Radius', self.emitter_radius, self.eradius_text, dv.EMITTER_RADIUS_MIN, dv.EMITTER_RADIUS_MAX,
                 lambda v: app.set_emitter(radius=round(float(v) * 2) / 2)),
                ('Sediment', self.emitter_sediment, self.esed_text, 0.0, 1.0,
                 lambda v: app.set_emitter(sediment=round(float(v), 2)))):
            row = ttk.Frame(box); row.pack(fill='x', pady=(2, 0))
            ttk.Label(row, text=label, width=10).pack(side='left')
            ttk.Scale(row, from_=lo, to=hi, variable=var, command=cmd, takefocus=False).pack(side='left', fill='x', expand=True)
            ttk.Label(row, textvariable=text, width=7).pack(side='left')
        row = ttk.Frame(box); row.pack(fill='x', pady=(4, 0))
        self.clear_btn = self._button(row, 'Remove placed, restore level\'s', app.clear_placed)
        self.clear_btn.pack(side='left')
        ttk.Label(box, text='Rate = height added (or drained) per cell per tick, 31 ticks a second; the shipped springs '
                            'have 0.66 with radius 2.5, the Map 9 lava vent 1.04 with radius 1.5. Sediment: mud a spring '
                            'carries (shipped 0 or 0.42); a drain with sediment also takes mud. Lava heat: lava vents '
                            '(2040 = the shipped vents). A drain empties its own cells, so above ~0.66 it is limited '
                            'by the water flowing in: a bigger radius drains faster, a higher rate does not. '
                            'Settings apply to the next source placed. Placed sources are never buried (no stored '
                            'height). Labels: * = placed, grey "off" = switched off. They are lost when another map '
                            'is loaded.',
                  wraplength=250, foreground='#666').pack(fill='x', pady=(4, 0))
        self.edit_note = ttk.Label(tab_edit, text='Painting works on the Python model (Map tab, or "Continue in model" '
                                   'from the live game); the game itself is never written to.',
                                   wraplength=260, foreground='#666')
        self.edit_note.pack(fill='x', pady=(4, 0))

        # ---- view
        box = self._section('Map view', tab_view)
        self.view = tk.StringVar(value=app.view)
        for view, text in VIEW_LABELS:
            self._radio(box, text, self.view, view, lambda: app.set_view(self.view.get())).pack(anchor='w')
        self.tex_labels = [label for _, label in engine_textures.ENTRIES]
        self.texture = tk.StringVar(value=engine_textures.LABELS[app.texture])
        self.tex_combo = self._combo(box, self.texture, self.tex_labels, self._set_texture, width=40)
        self.tex_combo.pack(fill='x', padx=(18, 0))

        # ---- overlays
        box = self._section('Show', tab_view)
        self.checks = {}
        for attr, text in (('overlay', 'Sources, totems, repulsors (O)'),
                           ('game_tex', "Game textures (F): water flow, sand / rock, grass"),
                           ('show_limit', "Cursor limit (the game's; outside dimmed)"),
                           ('show_scenery', 'Scenery meshes (islands, cliffs; natural view)'),
                           ('show_events', 'Terrain-change markers, live (D)')):
            v = self.checks[attr] = tk.BooleanVar(value=getattr(app, attr))
            self._check(box, text, v, lambda a=attr: self._set_flag(a)).pack(anchor='w')
        box = self._section('Layers (natural view)', tab_view)
        for attr, text in (('show_water', 'Water'), ('show_lava', 'Lava'), ('show_plants', 'Plants / fire'),
                           ('show_sand', 'Sand'), ('show_rock', 'Rock')):
            v = self.checks[attr] = tk.BooleanVar(value=getattr(app, attr))
            self._check(box, text, v, lambda a=attr: self._set_flag(a)).pack(anchor='w')

        # ---- sun and water (shading; water look in the textured natural view)
        import flowtex
        box = self._section('Sun and water', tab_view)
        self.water_choices = [('From level', None)] + [
            ('%d %s (%s)' % (i, name, levels), i) for i, (name, levels) in enumerate(zip(
                [m for m, _ in flowtex.WATER_MATERIALS],
                ('Story 7, 8, 10, challenges', 'Story 2, 3, 5, 9, 11', 'Story 1, 13', 'Story 6, 12', 'Story 4')))]
        self.water_choice = tk.StringVar(value=self.water_choices[0][0])
        row = ttk.Frame(box); row.pack(fill='x')
        ttk.Label(row, text='Water').pack(side='left')
        self._combo(row, self.water_choice, [t for t, _ in self.water_choices], self._water_changed, width=30).pack(
            side='left', fill='x', expand=True, padx=(4, 0))
        self.sun_dir, self.sun_height = tk.DoubleVar(value=dv.SUN_DEFAULT[0]), tk.DoubleVar(value=dv.SUN_DEFAULT[1])
        self.sun_level = tk.BooleanVar(value=True)
        self._check(box, 'Sun from level', self.sun_level, self._sun_level_toggled).pack(anchor='w', pady=(2, 0))
        self.cloud = tk.DoubleVar(value=flowtex.WATER_CLOUD)
        self.tilt = tk.DoubleVar(value=round(math.degrees(math.acos(1 / flowtex.WATER_VIEW_K)), 1))
        self.fog = tk.DoubleVar(value=flowtex.FOG_SCALE)
        self.look_texts = {}
        for key, label, var, lo, hi, cmd in (
                ('dir', 'Sun direction', self.sun_dir, 0, 360, lambda v: self._sun_changed()),
                ('height', 'Sun height', self.sun_height, 5, 90, lambda v: self._sun_changed()),
                ('cloud', 'Clouds', self.cloud, 0, 0.8, lambda v: self._look_changed(cloud=True)),
                ('tilt', 'Camera tilt', self.tilt, 0, 70, lambda v: self._look_changed(tilt=True)),
                ('fog', 'Fog', self.fog, 0, 3, lambda v: self._look_changed(fog=True))):
            row = ttk.Frame(box); row.pack(fill='x', pady=(2, 0))
            ttk.Label(row, text=label, width=12).pack(side='left')
            ttk.Scale(row, from_=lo, to=hi, variable=var, command=cmd, takefocus=False).pack(side='left', fill='x', expand=True)
            t = self.look_texts[key] = tk.StringVar()
            ttk.Label(row, textvariable=t, width=6).pack(side='left')
        v = self.checks['post_grade'] = tk.BooleanVar(value=app.post_grade)
        self._check(box, 'Game colour grading', v, lambda: self._set_flag('post_grade')).pack(anchor='w', pady=(2, 0))
        self._button(box, 'Game defaults', self._look_defaults).pack(anchor='w', pady=(4, 0))
        self._look_labels()

        # ---- display
        box = self._section('Display', tab_view)
        self.flip = tk.BooleanVar(value=app.flip)
        row = ttk.Frame(box); row.pack(fill='x')
        self._check(row, 'Flip vertically (V)', self.flip, lambda: app.set_flip(self.flip.get())).pack(side='left')
        self._button(row, 'Rotate (R)', app.rotate_view).pack(side='left', padx=(8, 0))
        row = ttk.Frame(box); row.pack(fill='x', pady=(4, 0))
        ttk.Label(row, text='Zoom:').pack(side='left')
        self._button(row, '-', lambda: app.zoom_step(-1)).pack(side='left', padx=(4, 0))
        self._button(row, '+', lambda: app.zoom_step(1)).pack(side='left', padx=(2, 0))
        self._button(row, 'Whole map', lambda: app.set_zoom(1)).pack(side='left', padx=(4, 0))
        self.zoom_text = tk.StringVar()
        ttk.Label(row, textvariable=self.zoom_text).pack(side='left', padx=(6, 0))
        self.smooth = tk.BooleanVar(value=app.smooth)
        self._check(box, 'Smooth when zoomed (off: crisp cells)', self.smooth,
                    lambda: (setattr(app, 'smooth', self.smooth.get()), setattr(app, 'dirty', True))).pack(anchor='w')
        ttk.Label(box, text='Mouse wheel zooms at the cursor (Ctrl + wheel with an edit tool); left-drag pans with the View tool, '
                            'Ctrl + left-drag with an edit tool.',
                  wraplength=250, foreground='#666').pack(fill='x')
        row = ttk.Frame(box); row.pack(fill='x', pady=(4, 0))
        ttk.Label(row, text='Window size:').pack(side='left')
        self.scale = tk.IntVar(value=app.scale)
        for s in (1, 2, 3):
            self._radio(row, '%dx' % s, self.scale, s, lambda: app.set_scale(self.scale.get())).pack(side='left', padx=(4, 0))
        self._button(box, 'Screenshot (S)', app.screenshot).pack(anchor='w', pady=(4, 0))
        # ---- slice: two points on the map -> side-on cross-section window
        box = self._section('Slice', tab_slice)
        ttk.Label(box, text='While this tab is open: left-click the map for point A, right-click for point B '
                            '(hold and drag to move them). The slice opens in its own window and follows the '
                            'simulation. Middle-drag still pans.',
                  wraplength=250).pack(fill='x')
        self.slice_text = tk.StringVar()
        ttk.Label(box, textvariable=self.slice_text, justify='left').pack(anchor='w', pady=(4, 0))
        row = ttk.Frame(box); row.pack(fill='x', pady=(4, 0))
        self.slice_open_btn = self._button(row, 'Open window', app.open_slice)
        self.slice_open_btn.pack(side='left')
        self._button(row, 'Swap A / B', app.swap_slice).pack(side='left', padx=(4, 0))
        self._button(row, 'Clear', app.clear_slice).pack(side='left', padx=(4, 0))
        box = self._section('Height scale', tab_slice)
        self.slice_whole = tk.BooleanVar(value=app.slice_whole)
        self._radio(box, 'Fit to the slice', self.slice_whole, False, lambda: app.set_slice_whole(False)).pack(anchor='w')
        self._radio(box, "Whole map's heights (compare slices)", self.slice_whole, True,
                    lambda: app.set_slice_whole(True)).pack(anchor='w')
        ttk.Label(tab_slice, text='Bottom to top: rock (grey, darker deeper down), sand, water (darker deeper, '
                                  'browner with sediment) or lava (by temperature), plants (a band on dry ground), '
                                  'air. One column per cell the line crosses; heights are stretched to fit, so '
                                  'slopes look steeper than in the game. Hover the slice for the values of a column '
                                  '(marked on the map in yellow).',
                  wraplength=260, foreground='#666').pack(fill='x', pady=(4, 0))

        # ---- fun: things the game does not do (model mode)
        box = self._section('Sea level', tab_fun)
        self.sea_custom = tk.BooleanVar(value=False)
        self.sea_check = self._check(box, 'Custom sea level', self.sea_custom, self._sea_toggled)
        self.sea_check.pack(anchor='w')
        row = ttk.Frame(box); row.pack(fill='x', pady=(2, 0))
        self.sea_value = tk.DoubleVar(value=0.0)
        self.sea_text = tk.StringVar()
        self.sea_scale = ttk.Scale(row, from_=0, to=SEA_LEVEL_MAX, variable=self.sea_value, takefocus=False,
                                   command=lambda v: self._sea_moved(float(v)))
        self.sea_scale.pack(side='left', fill='x', expand=True)
        ttk.Label(row, textvariable=self.sea_text, width=7).pack(side='left')
        self.sea_own_text = tk.StringVar()
        ttk.Label(box, textvariable=self.sea_own_text, foreground='#666').pack(anchor='w')
        box = ttk.Frame(tab_fun, padding=(6, 3)); box.pack(fill='x', pady=(0, 5))
        self.fun_btns = []
        for text, action, message in (
                ('Remove all water', 'remove_all_water', 'all water removed'),
                ('Remove all lava', 'remove_all_lava', 'all lava removed'),
                ('Remove all sand', 'remove_all_sand', 'all sand removed'),
                ('Remove all plants', 'remove_all_plants', 'all plants removed'),
                ('Grow plants everywhere', 'grow_all', 'plants grown wherever they can live'),
                ('Swap water and lava', 'swap_water_lava', 'water and lava swapped'),
                ('Set everything on fire', 'ignite_all', 'every plant set on fire')):
            b = self._button(box, text, lambda a=action, m=message: app.fun(a, m))
            b.pack(fill='x', pady=(0, 2))
            self.fun_btns.append(b)
        box = self._section("Another map's water", tab_fun)
        self.pour_level = tk.StringVar(value=self._level_label(self._default_level()))
        c = self._combo(box, self.pour_level, list(self.level_labels), width=32)
        c.pack(fill='x')
        b = self._button(box, 'Pour its water and lava onto this map',
                         lambda: app.pour_from_level(self.level_labels.get(self.pour_level.get())))
        b.pack(fill='x', pady=(2, 0))
        self.fun_btns.append(b)
        self.pour_combo = c

        ttk.Label(f, text='Hover the map for cell values.  Esc quits.', foreground='#666').pack(anchor='w', pady=(6, 0))

    # ---- widget helpers (no keyboard focus, so Space / letters keep working as shortcuts)
    def _section(self, title, parent=None):
        box = ttk.LabelFrame(parent or self.frame, text=title, padding=(6, 3))
        box.pack(fill='x', pady=(0, 5))
        return box

    def _tab(self, title):
        page = ttk.Frame(self.tabs, padding=(4, 6))
        self.tabs.add(page, text=title)
        return page

    def _button(self, parent, text, cmd):
        return ttk.Button(parent, text=text, command=cmd, takefocus=False)

    def _lava_key(self, temperature):
        """Radio key of a brush lava temperature (simulator units), '' if it is none of the game's."""
        return next((k for k, _, t in self.dv.LAVA_BRUSH_TEMPERATURES if abs(t - temperature) < 1e-3), '')

    def _radio(self, parent, text, var, value, cmd=None):
        return ttk.Radiobutton(parent, text=text, variable=var, value=value, command=cmd, takefocus=False)

    def _check(self, parent, text, var, cmd):
        return ttk.Checkbutton(parent, text=text, variable=var, command=cmd, takefocus=False)

    def _combo(self, parent, var, values, on_select=None, width=36):
        c = ttk.Combobox(parent, textvariable=var, values=list(values), state='readonly', width=width,
                         height=min(30, max(1, len(values))))

        def selected(_e):
            self.root.focus_set()                    # give the keys back to the map
            if on_select:
                on_select()
        c.bind('<<ComboboxSelected>>', selected)
        return c

    def _default_level(self):
        n = self.dv.level_number(self.app.src)
        hit = [x for x in self.levels if n and x.startswith('ALPHA_Map%d_' % n) and 'Demo' not in x]
        return hit[0] if hit else (self.levels[0] if self.levels else '')

    # ---- actions
    def _tab_changed(self):
        """The Slice tab turns map clicks into placing its points; leaving it goes back to View."""
        self.root.focus_set()
        on_slice = self.tabs.select() == str(self.tab_slice)
        if on_slice and self.app.tool != 'slice':
            self.app.set_tool('slice')
        elif not on_slice and self.app.tool == 'slice':
            self.app.set_tool('inspect')

    def _look_labels(self):
        self.look_texts['dir'].set('%d' % round(self.sun_dir.get()))
        self.look_texts['height'].set('%d' % round(self.sun_height.get()))
        self.look_texts['cloud'].set('%.2f' % self.cloud.get())
        self.look_texts['tilt'].set('%d' % round(self.tilt.get()))
        self.look_texts['fog'].set('x%.1f' % self.fog.get())

    def _sun_changed(self):
        if getattr(self, '_sun_syncing', False):
            return
        self.sun_level.set(False)
        self.app.set_sun(self.sun_dir.get(), self.sun_height.get())
        self._look_labels()

    def _sun_level_toggled(self):
        self.app.set_sun(self.sun_dir.get(), self.sun_height.get(), from_level=self.sun_level.get())

    def _sync_sun(self):
        """Show the sun in use (the level's own while 'Sun from level' is on)."""
        import flowtex
        sun = getattr(self.app, 'sun', None)
        if sun and self.sun_level.get() and (round(self.sun_dir.get(), 1), round(self.sun_height.get(), 1)) != (round(sun[0], 1), round(sun[1], 1)):
            self._sun_syncing = True
            self.sun_dir.set(sun[0]); self.sun_height.set(sun[1])
            self._sun_syncing = False
            self._look_labels()
        if self.sun_level.get() and abs(self.cloud.get() - flowtex.WATER_CLOUD) > 1e-3:   # the level's clouds
            self.cloud.set(flowtex.WATER_CLOUD)
            self._look_labels()

    def _look_changed(self, cloud=False, tilt=False, fog=False):
        self.app.set_water_look(cloud=self.cloud.get() if cloud else None, tilt=self.tilt.get() if tilt else None,
                                fog=self.fog.get() if fog else None)
        self._look_labels()

    def _water_changed(self):
        choice = dict(self.water_choices)[self.water_choice.get()]
        self.app.set_water_look(override=choice)

    def _look_defaults(self):
        import flowtex
        self.tilt.set(60.0)
        self.fog.set(1.0)
        self.water_choice.set(self.water_choices[0][0])
        self.sun_level.set(True)
        self.app.set_sun(from_level=True)
        self.app.set_water_look(override=None, tilt=60.0, fog=1.0)
        self.cloud.set(flowtex.WATER_CLOUD)   # set_sun(from_level) applied the level's own
        self.checks['post_grade'].set(True); self._set_flag('post_grade')
        self._look_labels()

    def _set_flag(self, attr):
        if attr.startswith('show_') and attr not in ('show_limit', 'show_events', 'show_scenery'):
            self.app.set_layer(attr, self.checks[attr].get())
            return
        setattr(self.app, attr, self.checks[attr].get())
        self.app.dirty = True

    def _sea_toggled(self):
        self.app.set_sea_level(round(self.sea_value.get(), 1) if self.sea_custom.get() else None)

    def _sea_moved(self, v):
        if not self.app.is_model():
            return
        self.sea_custom.set(True)
        level = round(v, 1)
        if getattr(self.app.src, 'sea_level', None) != level:
            self.app.src.set_sea_level(level)     # straight to the model: no status message per slider step

    def _set_texture(self):
        i = self.tex_labels.index(self.texture.get())
        while engine_textures.ENTRIES[i][0] == '--':          # a group header: take the first entry below it
            i += 1
        self.app.set_texture(engine_textures.ENTRIES[i][0])

    def _level_label(self, name):
        return next((k for k, v in self.level_labels.items() if v == name), name)

    def _current_level(self):
        return self.level_labels.get(self.level.get(), self.level.get())

    def _show_saves(self):
        """List the chosen level's saves (all profiles, newest at the top), then New (the empty map).
        The newest save is selected (New when there are none)."""
        name = self._current_level()
        self.shown_saves = [d for d in self.saves if d['level'] == name]
        self.save_list.delete(0, 'end')
        for d in self.shown_saves:
            self.save_list.insert('end', d['label'])
        self.save_list.insert('end', EMPTY_MAP)
        self.save_list.selection_set(0)

    def _load_selected(self):
        sel = self.save_list.curselection()
        i = sel[0] if sel else len(self.shown_saves)
        if i < len(self.shown_saves):
            self.app.load_save(self.shown_saves[i]['path'])
        else:
            self.app.load_level(self._current_level())

    def _open_file(self):
        import sav_sources, compare_sim
        path = filedialog.askopenfilename(parent=self.root, title='Open a From Dust map or save',
                                          initialdir=sav_sources.PROGRESS_DIR,
                                          filetypes=[('From Dust maps / saves', '*.sav *.SAV'), ('All files', '*.*')])
        self.root.focus_set()
        if not path:
            return
        if os.path.normcase(os.path.dirname(os.path.abspath(path))) == os.path.normcase(os.path.abspath(compare_sim.SAVES)):
            self.app.load_level(os.path.splitext(os.path.basename(path))[0])
        else:
            self.app.load_save(path)

    # ---- state -> widgets (every frame; only writes what changed)
    @staticmethod
    def _put(var, value):
        if var.get() != value:
            var.set(value)

    def sync(self):
        if self.tabs.select() == str(self.tab_script):
            self.script.sync()
        self._sync_sun()
        app, dv = self.app, self.dv
        src = app.src
        model = app.is_model()
        if model:
            t = level_names.title(getattr(src, 'level_name', None))
            what = 'Python model: %s%s' % ((t + ' | ') if t else '', src.label or 'model')
        elif isinstance(src, dv.CompareSource):
            what = 'Live game + model in lockstep (showing: %s)' % app.compare_mode()
        elif isinstance(src, dv.LiveGame):
            what = 'Live game (read-only)'
        else:
            what = 'Nothing loaded'
        if app.loading:
            what += '\nloading %s ...' % app.loading
        self._put(self.source_text, what)
        self._enable(self.takeover_btn, isinstance(src, dv.LiveGame) and app.frame is not None)
        comparing = isinstance(src, dv.CompareSource)
        self._enable(self.compare_btn, comparing or (isinstance(src, dv.LiveGame) and app.frame is not None))
        label = 'Re-sync model (C)' if comparing else 'Compare with model (C)'
        if self.compare_btn.cget('text') != label:
            self.compare_btn.configure(text=label)
        self._enable(self.show_btn, comparing)
        nxt = {'game': 'model', 'model': 'differences', 'differences': 'game'}.get(app.compare_mode(), 'model')
        label = 'Next: %s (G)' % nxt
        if self.show_btn.cget('text') != label:
            self.show_btn.configure(text=label)
        for w in [self.pause_btn, self.step_btn] + self.speed_btns:
            self._enable(w, model)
        if model:
            label = 'Resume (Space)' if src.paused else 'Pause (Space)'
            if self.pause_btn.cget('text') != label:
                self.pause_btn.configure(text=label)
            self._put(self.speed, src.speed)
        self._put(self.view, app.view)
        self._put(self.texture, engine_textures.LABELS.get(app.texture, app.texture))
        self._put(self.tool, app.tool)
        self._put(self.brush_radius, app.brush_radius)
        self._put(self.radius_text, '%d' % app.brush_radius)
        self._put(self.strength_text, '%.1f/s' % app.brush_strength)
        self._put(self.lava_choice, self._lava_key(app.lava_temperature))
        self._put(self.emitter_radius, app.emitter_radius)          # the wheel changes it
        self._put(self.erate_text, '%.2f' % app.emitter_rate)
        self._put(self.eradius_text, '%g' % app.emitter_radius)
        self._put(self.esed_text, '%.2f' % app.emitter_sediment)
        self._put(self.etemp_text, '%.0f' % (app.vent_temperature * 8))
        self._enable(self.clear_btn, model)
        want = self.source_box if app.tool in dv.EMITTER_TOOLS else \
            self.sphere_box if app.tool == 'sphere' else self.brush_box   # one settings box at a time
        if not want.winfo_manager():
            for other in (self.brush_box, self.source_box, self.sphere_box):
                if other is not want:
                    other.pack_forget()
            want.pack(fill='x', pady=(0, 5), before=self.edit_note)
        self._put(self.sphere_text, app.sphere.describe())
        self._put(self.zoom_text, '%gx' % app.zoom)
        self._put(self.smooth, bool(app.smooth))
        for attr, v in self.checks.items():
            self._put(v, bool(getattr(app, attr)))
        self._put(self.flip, bool(app.flip))
        self._put(self.scale, app.scale)
        self._sync_totems(src if model else None)
        for w in [self.sea_check, self.sea_scale] + self.fun_btns:
            self._enable(w, model)
        self._enable(self.pour_combo, model, readonly=True)
        if model:
            custom = src.sea_level
            own = src.level_sea_level()
            self._put(self.sea_custom, custom is not None)
            if custom is None:                      # the slider waits at the level's own height
                self._put(self.sea_value, round(own, 1))
            self._put(self.sea_text, '%.1f' % (own if custom is None else custom))
            self._put(self.sea_own_text, "Level's own now: %.1f%s" % (
                own, ' (tide)' if getattr(src.schedule, 'tide', None) is not None else ''))
        else:
            self._put(self.sea_own_text, '')
        a, b = app.slice_a, app.slice_b
        fmt = lambda c: 'col %d, row %d' % (c[1], c[0]) if c else '(not set)'
        text = 'A: %s\nB: %s' % (fmt(a), fmt(b))
        if a and b:
            text += '\nlength %.0f cells' % ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
        self._put(self.slice_text, text)
        self._enable(self.slice_open_btn, bool(a and b) and app.slice_win is None)
        self._put(self.slice_whole, bool(app.slice_whole))
        name = getattr(src, 'level_name', None)
        if name is None and not model:              # live / compare: the story level from the totems (once found)
            n = self.dv.level_number(src)
            hit = [x for x in self.levels if n and x.startswith('ALPHA_Map%d_' % n) and 'Demo' not in x]
            name = hit[0] if hit else None
        if (src, name) != self._shown_src:          # a new map or a new live level: point the level list at it
            self._shown_src = (src, name)
            if name in self.levels and self._current_level() != name:
                self._put(self.level, self._level_label(name))
                self._show_saves()

    @staticmethod
    def _enable(w, on, readonly=False):
        want = ('!disabled', 'readonly') if (on and readonly) else (('!disabled',) if on else ('disabled',))
        if on != (not w.instate(['disabled'])):
            w.state(want)

    def _sync_totems(self, src):
        """One checkbox per totem (model mode): ticked = village built."""
        totems = getattr(src, 'totems', None) or []
        key = (id(src), id(totems), len(totems))
        if key != self._totem_key:
            self._totem_key = key
            for w in self.totem_frame.winfo_children():
                w.destroy()
            self.totem_vars = []
            if not totems:
                ttk.Label(self.totem_frame, text='(model mode, levels with totems)', foreground='#666').pack(anchor='w')
            for i, t in enumerate(totems):
                v = tk.BooleanVar(value=bool(t.get('built')))
                self._check(self.totem_frame, '', v, lambda t=t, v=v: self._toggle_totem(t, v)).grid(row=i, column=0, sticky='w')
                self.totem_vars.append((t, v))
        for i, (t, v) in enumerate(self.totem_vars):
            self._put(v, bool(t.get('built')))
            w = self.totem_frame.grid_slaves(row=i, column=0)
            text = self._totem_text(i, t)
            if w and w[0].cget('text') != text:
                w[0].configure(text=text)

    @staticmethod
    def _totem_text(i, t):
        songs = '+'.join(k for k in ('water', 'lava') if t.get(k))
        return 'totem p%d at %d, %d%s' % (t.get('power', i), t['col'], t['row'], (', repels ' + songs) if songs else '')

    def _toggle_totem(self, t, v):
        if bool(t.get('built')) != v.get():
            self.app.toggle_totem(t)
