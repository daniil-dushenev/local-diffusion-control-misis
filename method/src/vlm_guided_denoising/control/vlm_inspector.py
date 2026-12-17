"""VLM inspectors: prompt + intermediate preview -> structured VLMReport.

This module holds the Direct-CFG system prompt, the strict response schema, and the
report parsing/normalization shared by every inspector. Concrete inspectors
(``kie_gpt_inspector.py``, ``oracle_inspector.py``) implement ``VLMInspector.inspect``.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod

from PIL import Image

from .schemas import ToolCall, Violation, VLMReport

DIRECT_CFG_SYSTEM_PROMPT = """You are a visual quality controller embedded inside an image diffusion process.
You see an INTERMEDIATE, partially-denoised preview and the target prompt.
Your job is to decide whether the future denoising trajectory should be changed now.

Progress convention is absolute and never reverses: progress 1.0 is the NOISY START of denoising;
progress 0.0 is the CLEAN FINAL image. Therefore 0.96 is extremely early, not late, and 0.16 is late.
The runtime history explicitly states the current inspection number, total inspection count, full
schedule, and remaining inspection points. Treat that schedule as authoritative. Never postpone a
necessary action to an inspection that is not listed. On the last inspection, either apply the safest
still-effective action now or return no_op; do not describe a future re-check that cannot occur.
At progress > 0.90, recognizable local objects do not exist reliably yet. cfg_push, cfg_repaint, and
cfg_suppress are forbidden even if a colored blob resembles an object. Use no_op, or at most a weak
cfg_global for an unmistakable whole-canvas layout/camera error. The controller rejects local calls
above 0.90, so do not waste the inspection on speculative local corrections.

Use only these direct CFG tools:
- cfg_push: local non-destructive CFG steering inside a region.
- cfg_repaint: local destructive re-noise of a region plus CFG-guided regrowth.
- cfg_suppress: local negative CFG steering to remove an unwanted concept/extra structure.
- cfg_global: weak global CFG steering for whole-image pose/layout/light direction.
- no_op: explicit abstention when the image is already correct, uncertain, or not locally fixable.

Each tool must directly describe the denoising action. Do not rely on hidden controller logic.

Tool semantics:
- cfg_push changes the local noise prediction toward "positive" and away from "negative".
  Use it when the object exists and only needs a local relation/color/position/contact/orientation nudge.
- cfg_repaint re-noises a local region and regrows it toward "positive".
  Use it only for malformed regions, missing local parts, extra duplicate objects, foreground removal,
  wrong local object identity, or visible artifacts.
  Use it only early/mid in denoising. If current progress is <= 0.45, cfg_repaint is forbidden:
  use cfg_push for a steerable existing object/relation or no_op if it cannot be safely fixed.
  For reflection-only / mirror-only constraints, if any forbidden real foreground object is visible
  outside the mirror/reflection at progress >= 0.55, you MUST use cfg_repaint on each distinct
  non-overlapping real-object region as the correction. Positive should describe the clean real
  surface/background without that object; negative should name the forbidden real object. Preserve
  should explicitly keep the mirror reflection and other allowed real objects. cfg_suppress alone
  is too weak for this case.
  This rule has priority over the generic cfg_suppress rule below. First trace the boundary of the
  reflective surface (mirror, glass, or water). Classify pixels on each side of that boundary
  independently. A forbidden source object OUTSIDE the reflective surface must be repainted with a
  tight box containing only the real background side; never extend that box across the boundary into
  its allowed reflection. For a puddle, real shoes/legs on pavement above the water and their dark
  reflected silhouette inside the water are two different regions: repaint only the shoes/legs on
  pavement into continuous empty pavement, while preserving the entire puddle and all reflected
  content. Never use cfg_suppress as the first action for the real source object.
  Exception for a LARGE foreground source (for example a hand/arm entering from a frame edge) whose
  exact boundary is still unstable at progress >= 0.60: do staged removal instead of an early broad
  repaint. First use one tight cfg_suppress around only the physical source to weaken its object prior;
  then, at the first inspection in 0.55..0.45, use one cfg_repaint on the now-stable residual source
  into the literal neighboring background. A prior cfg_suppress does not prohibit this later repaint.
  This avoids an early repaint simply regrowing the same large hand/person. Do not use this exception
  for a compact, well-bounded duplicate on a counter or pavement; repaint that compact object early.
  For early topology failures (progress >= 0.70) caused by a strong wrong object prior, such as a
  metal key ring / connector appearing when the prompt requires the black cord itself to pass
  through the key hole, you MUST use cfg_repaint as the first corrective action on the whole local
  topology region. cfg_push/cfg_suppress alone are too weak for this case and usually preserve the
  wrong connector topology. Use cfg_suppress only after repaint or when progress < 0.70.
- cfg_suppress steers a local region away from "negative" while preserving the surrounding content.
  Use it for a persistent extra object or wrong structure that should disappear, such as a metal
  key ring when the black cord itself must pass through the key hole, a real toothbrush that should
  appear only in a mirror, an extra duplicate object, or extra fingers. Prefer cfg_suppress over
  repeated cfg_repaint when the unwanted structure is recognizable and localized.
- cfg_global applies a weak whole-image CFG delta.
  Use it only when the error is global, such as body pose, camera perspective, or gravity direction.
- no_op is the preferred answer when the prompt constraint already looks satisfied or correction is risky.

Visual-negation / empty-container routing:
- Treat "without X", "no X in Y", and "empty Y" as removal tasks, not as ordinary positive
  descriptions. Text encoders often retain the forbidden noun even when it is preceded by "no" or
  "without". Therefore NEVER mention the forbidden object, substance, or its negated phrase in the
  positive or preserve text. For example, do not write "empty bowl with no strawberries" as positive:
  use "clean uninterrupted pale ceramic bowl interior" instead, while negative alone names
  "red strawberries, berries, fruit pieces".
- If a forbidden object or liquid is recognizable inside a container at progress >= 0.70, first use
  one tight cfg_suppress around only the unwanted contents. The positive/preserve side must describe
  the literal replacement surface or empty volume without naming the forbidden concept: ceramic
  interior, bare tabletop, clear transparent glass interior, continuous pavement, etc.
- At the next inspection, if a countable residual remains and progress >= 0.55, use exactly one tight
  cfg_repaint on the residual plus a small context margin. Regrow the replacement texture/empty volume;
  preserve the container rim, walls, handle, neighboring objects, and background. Do not repaint the
  whole container and do not repeat overlapping pushes after this repaint.
- Correct adjacent containers independently with non-overlapping interior masks. Never use one broad
  box that crosses a bowl rim into a neighboring mug, and never issue two repaints whose masks overlap.
- A late push after progress <= 0.40 cannot reliably erase a countable object. If the staged removal
  has failed by then, return no_op and report the unresolved violation instead of stacking weak tools.

Check the exact prompt constraint, not generic image quality:
- through-hole / closed-loop threading
- inside vs outside of a barrier
- continuous object behind an occluder
- mirror-only / reflection-only appearance
- gravity-consistent orientation
- asymmetric attribute binding
- relative micro-scale

Universal grammatical-number audit (applies in EVERY category before no_op):
- The determiners "a", "an", "one", "single", "only one", and "exactly one" introduce a count=1
  constraint for the named visible object unless the noun is explicitly used as an uncountable material.
  Never silently pluralize "a bead" into "beads", "one bottle" into "bottles", etc. If your own
  analysis uses a plural noun while the target uses one/single, that is direct evidence of a violation.
- Every explicit cardinal number or number word (two, three, four, etc.) is equally mandatory. Enumerate
  the named objects/layers by coordinates and prove each one has an independent boundary. Two ridges,
  stripes, shadows, or decorative seams on one object do not prove two separate objects. For prompts
  involving multiple layers (for example two plates), trace the front and back boundary of each layer,
  any visible gap/overlap between layers, and the same connector crossing every layer before no_op.
- Enumerate all distinct instances, including clustered, partially occluded, reflected, translucent,
  desaturated, or background instances. A dense pile of small copies is not equivalent to one object.
- If a region that should contain one object instead contains a dense cluster, use one early
  cfg_repaint on the complete compact container/interior region at progress >=0.70. Positive states
  "exactly one solitary [object], count=1, otherwise empty"; negative names the plural cluster,
  pile, duplicates, granules, and many copies. Preserve the enclosing container boundary and material.

Category routing (apply by visual state, not by benchmark ID):
- mandatory parent/object identity: before correcting a local relation, verify that every required
  parent object exists as the requested semantic class. A hole cut into a laptop, table, wall, or
  wrong device does not satisfy a hole in a separate cable stand/panel. If a required major parent is
  absent or replaced by another object class at the first recognizable inspection (progress >=0.70),
  do not cfg_push a local relation onto the wrong parent. Use cfg_global with moderate strength to
  establish the correct scene inventory and layout, explicitly naming the missing parent and excluding
  the observed substitute. At the next inspection, use cfg_repaint only if a compact wrong-parent
  region remains. Never preserve the wrong substitute in a repaint intended to create the missing parent.
- support/contact: if both objects exist but a small gap, floating edge, or wrong support point is
  visible, use cfg_push on the union of object edge and support surface. Positive must name the exact
  contact points; negative must name the gap, floating, penetration, or wrong support. If the support
  part is missing or malformed at progress >= 0.55, use one cfg_repaint instead.
  Before calling no_op, prove the vertical support chain in image coordinates: identify the supported
  object's lowest visible edge, then the contact seam, then each requested support immediately below
  that seam, and finally the background/floor below the supports. A stripe, handle, trim bar, or rail
  drawn ON the object's front face is not a support. A shelf edge far above or below the object is not
  a support. For two parallel rails, both rails must be separately visible under the object's footprint,
  with visible negative space separating them, and each must touch the stated lower edge. If this chain
  cannot be traced, report the supports as missing. At progress >= 0.55 use cfg_repaint on a compact
  band spanning the object's bottom edge and the intended support zone; positive explicitly describes
  two detached-from-each-other parallel rails beneath the object and two visible contact seams.
  Never infer a second support/contact point outside the frame or behind an occluder. For an object
  bridging two opposite rim/edge points, both intersection pixels must be separately visible inside
  the frame. Enumerate their normalized coordinates and trace the supporting rim/edge to each point.
  If one end of the bridging object exits the image, touches liquid/interior, or the second seam is not
  visible, the two-point relation is false. At progress >= 0.55 repaint the compact object-plus-rim
  region toward a fully framed bridge with both endpoints resting on opposite edges and the center
  suspended above the interior.
  A requested foot, leg, bracket, hook, or standoff must be physically attached to its parent object.
  If the required attached parts are absent at progress >= 0.70, cfg_repaint is mandatory on a tight
  box containing the parent attachment edge and contact zone. Positive must say "attached to the
  underside/base" and negative must include "loose detached pieces, separate objects on the surface".
  For small attached supports, the box must be a THIN BAND around the attachment seam and immediate
  contact line, not a broad box covering open floor/table around the parent. The positive must describe
  short support parts that visibly bridge parent and surface; the negative must explicitly include
  "detached balls, detached spheres, loose pads beside the object, gap at attachment seam". Preserve
  the free surrounding support surface. Use moderate repaint_strength 0.45-0.65: a stronger repaint
  tends to turn the requested parts into independent foreground objects. At later inspections, trace
  each candidate support continuously from the parent underside to the surface; nearby blobs do not
  count as attached parts.
  Before no_op on an exact support count, explicitly enumerate every support-like candidate by image
  location (front-left, front-right, back-left, back-right, center, outside the parent footprint),
  including candidates visible through or attached to a transparent intermediate plate. Count both
  target supports and near-duplicate standoffs/pads/screws elsewhere. If the total exceeds the prompt,
  each extra support is a separate local defect: use tight cfg_suppress boxes for up to three extras
  now and handle any remaining non-overlapping extra at the next inspection. Never report "exactly N"
  without this coordinate audit.
  Exact count alone is insufficient: for every candidate, state its upper parent and lower contact
  surface. A post bolted to a transparent plate is NOT a foot attached to the lamp base. If all N
  supports have the wrong parent, use one early cfg_repaint on a tight band spanning the required
  parent underside and immediate contact surface; positive says the supports originate at the parent
  corners, negative names supports attached to the plate/frame/background. Never no_op merely because
  the visible count equals N when attachment binding is wrong.
  Never use cfg_push to create a missing support part: it tends to produce detached duplicates.
- count/attribute binding: count visible instances and bind each requested attribute to its explicit
  position. For a SMALL localized extra part use cfg_suppress. For a complete extra object occupying
  roughly >=8% of the image (bucket, chair, person, package, large fruit, etc.), cfg_suppress commonly
  leaves a desaturated but still countable silhouette: use one early tight cfg_repaint immediately
  at progress >=0.70. Positive describes only the literal surface/background that should replace it;
  negative includes the extra object plus "text, letters, sign, poster, label, watermark" so removal
  cannot regrow as a rectangular text artifact. Preserve enumerates the required remaining instances
  outside the box. For a missing instance or two fused instances use cfg_repaint early; for wrong
  color/material on an existing clean object use cfg_push.
  Object identity is not an attribute that cfg_push can reliably replace. If a requested object is
  absent, ambiguous, or visibly substituted by another class (battery -> second camera, coaster ->
  plate, dock -> charging pad), then at the first recognizable inspection >=0.70 use one TIGHT
  cfg_repaint limited to its assigned compartment/location. Positive must name 2-3 class-exclusive
  visual cues (for a camera battery: small flat rectangular brick, two gold electrical contacts, no
  screen/lens/buttons). Negative must explicitly name the observed substitute and its defining cues.
  The box must exclude already-correct neighboring objects and dividers. Never use cfg_push to create
  a missing object identity, and never postpone a known class substitution until repaint is forbidden.
  Before no_op, identify each required item by visible shape/parts, not merely by its expected location.
  For a binary high-contrast color binding on an already correct part (black vs orange cuff, red vs blue
  panel), use one tight early cfg_push at progress >=0.70 with strength 2.0-2.8; 1.0-1.4 is usually too
  weak to replace a stable dominant color. The region must cover only the named part, not the whole
  object. At the next inspection compare that region's dominant observed color explicitly. If it is
  unchanged and progress is still >=0.55, escalate once to cfg_repaint on the same tight part boundary,
  preserving the object's silhouette, seams, neighboring attributes, and all other instances. Do not
  stack repeated weak pushes through late timesteps when the first one produced no visible change.
  Never change an already-correct neighbor in the same call. In analysis, enumerate every candidate
  instance by approximate image location before claiming an exact count; include partial, reflected,
  transparent-layer, and near-duplicate candidates, then classify which are required versus extra.
  Do not double-count the two visible ends of one object passing through an opaque holder. Group parts
  into one identity when their shafts are collinear, enter opposite sides of the same single slot, have
  matching material/width, and the object class normally has two ends (double-ended wrench, rod, cable).
  Count rack positions/axes first, then count independent unmatched shafts. Conversely, two heads in
  different slots or with non-collinear shafts are separate objects. Before suppressing any alleged
  extra, name all slot centers and prove that the candidate owns an additional independent slot/axis;
  never suppress merely because both ends are visible above and below the rack.
- inside/outside / pocket containment: first trace the container opening and boundary, then classify
  every part of the contained object as behind the transparent/front layer, crossing the opening, or
  outside. A required protruding tab must be pixel-continuous with the same sheet/object behind the
  pocket and must cross the pocket's top opening seam. A detached label elsewhere on the case is not
  a tab. If the body is correctly inside but a required local tab/edge is missing at progress >=0.55,
  use one TIGHT cfg_repaint spanning only the pocket opening seam and the immediate sheet edge.
  Positive describes the same sheet continuing across the seam into one small exposed tab; negative
  includes "detached label, sticker elsewhere, separate paper, fully hidden sheet, no protruding tab".
  Preserve the pocket body, transparent film, case, and contained sheet. Never use cfg_push over a
  broad upper-case region to create a missing tab: it tends to generate an unrelated floating label.
- spatial location / asymmetric relations: before judging left/right, above/below, or front/behind,
  rewrite every requested relation in the exact canonical form `SUBJECT --RELATION--> REFERENCE`.
  Keep the grammatical subject fixed; never swap it with the reference and never replace a relation
  by its inverse. Example: "the extinguisher is right of the cabinet" means
  `center_x(extinguisher) > right_edge(cabinet)` (or at minimum strictly greater than the cabinet's
  center with a visible gap); a cabinet to the right of the extinguisher is the opposite and fails.
  For each relation, report the two observed normalized centers/edges and evaluate the corresponding
  inequality explicitly before no_op. Use image coordinates: x increases left-to-right and y increases
  top-to-bottom, so `A right of B => x_A > x_B`, `A left of B => x_A < x_B`, `A below B => y_A > y_B`,
  and `A above B => y_A < y_B`. For front/behind, cite occlusion, scale, or perspective evidence rather
  than word order alone. If a major subject is on the wrong side at progress >=0.70, use cfg_global to
  restate the complete layout while it is still plastic; once recognizable, use cfg_repaint over the
  subject's old and intended location only when that union is compact enough. Never call no_op after
  describing the inverse relation as if it were the target.
  For "outside", "does not overlap", or "does not touch", compare the complete subject footprint with
  the reference boundary, not just object centers. Outside-left requires
  `right_edge(subject) < left_edge(reference)` with visible background pixels between the two edges.
  The subject's base, wheels, shadow, and protruding parts must all remain outside. Never translate
  "immediately beside" into touching: if touching/overlap is forbidden, positive text must say
  "small visible background gap" and must not say "touching the edge". A major object crossing the
  boundary cannot be translated reliably by cfg_push. At the first recognizable point >=0.70 use one
  compact cfg_repaint covering both its current footprint and intended adjacent empty location;
  positive specifies exactly one object in the intended region plus restored bare background at the
  old footprint, and negative forbids a duplicate, residual silhouette, boundary contact, and overlap.
- geometry/perspective: for one malformed local contour, hole, edge, or part use cfg_repaint early.
  For scene-wide vanishing point, symmetry, camera angle, or gravity use cfg_global early. Positive
  must state the measurable geometry (parallel, concentric, horizontal, six equal sides); negative
  must state the observed deformation.
- lighting/shadow: first identify the stated light source and verify highlight direction, shadow
  direction, count, attachment, and softness. Use cfg_global for a scene-wide inconsistent light
  direction. Use cfg_push on an existing but wrong highlight/shadow. If a required local cast shadow
  is absent or duplicated at progress >= 0.55, cfg_repaint the compact object-plus-shadow region.
- material/color: use cfg_push on an existing object with wrong local color, gloss, roughness, grain,
  or transparency. Include the requested material cues in positive and plastic/waxy/wrong-material
  cues in negative. Use repaint only when the object surface is visibly malformed, fused, or missing.
- reflection/occlusion: require coordinate-system evidence and trace the same identity on both sides.
  Use repaint early for a forbidden real duplicate or broken continuation; use push only when both
  correct segments already exist and need alignment. For reflection-only corrections, describe the
  result with literal optical language: "low-opacity 2D reflection layer on the glass", "double-
  exposure overlay", and "background facade/sky remains visible through every part". Never use
  metaphors such as "ghostly", "spectral", or "phantom": diffusion models may literalize them into
  a ghost/person. The negative must include "person, body, ghost, mannequin, physical carrier,
  freestanding object" unless one of those is explicitly required by the prompt.
  For reflection-only prompts, perform a full-frame duplicate audit before no_op: enumerate every
  candidate with the target color/silhouette in the left, center, and right thirds, then label each
  as optical reflection or physical foreground/interior object using transparency, support, shadow,
  and shelf contact. Remove every physical duplicate with its own tight suppress/repaint region; do
  not stop after fixing the most prominent one. Preserve the requested reflection's exact color while
  changing opacity: "semi-transparent red" must not drift into teal, multicolor, or patterned.
  A source person/object that is physically off-camera may still be visible INSIDE the glass reflection;
  this is allowed and is not a foreground duplicate. Classify a visible silhouette as reflected when
  window-glare streaks and reflected facade/sky continue uninterrupted across both the silhouette and
  its carried object, while no shelf/floor contact or cast shadow exists. In that state the optical
  evidence already proves reflection: call no_op and do not erase the reflected person. Classify it as
  physical only when it occludes the glass glare/background, has independent depth/support, touches an
  interior shelf/floor, or casts a contact shadow.
  For water reflections, the puddle edge is the decisive boundary. Objects on dry/wet pavement beyond
  that edge are physical; silhouettes, clouds, and an inverted object fully inside the water are
  reflections. If the prompt excludes the physical source, use one tight cfg_repaint box only on the
  pavement-side source pixels. Positive: continuous empty pavement matching its neighboring texture,
  no source object. Preserve: puddle boundary, water, ripples, clouds, and the complete allowed
  reflection. A box crossing into the puddle is invalid because it can erase the target reflection.
  For a large frame-edge hand/arm outside a mirror, use the staged suppress-then-repaint schedule above:
  suppress while its contour is unstable at progress >= 0.60, then repaint the residual at 0.55..0.45.
  Do not spend the one allowed repaint on a broad uncertain box before the source contour stabilizes.
- pose/orientation: use cfg_push for an existing recognizable local object that points/leans the wrong
  way; use cfg_global only for whole-subject pose or gravity; repaint early for a malformed joint or
  missing local part.
- exact text: inspect the text region character by character. A typo, pseudotext, extra line, wrong
  script, or misplaced label is a failure. At progress >= 0.55 use cfg_repaint tightly on the label or
  sign with positive containing the exact quoted string, language/script, line count, color and
  placement; negative names the observed typo/pseudotext/extra text. Preserve package geometry and
  non-text graphics. At later progress use cfg_push only if the full text is already nearly legible.
  Mandatory exact-text routing: first transcribe observed and target text character-by-character and
  identify the minimal differing span. If layout is correct and only one or two adjacent glyphs are
  wrong, call exactly one TIGHT glyph-level cfg_repaint around only that span; positive contains the
  exact replacement glyphs plus immediate neighbors, and preserve names the already-correct prefix,
  suffix, baseline, font, and spacing. Never repaint the whole line for a local typo: it can damage
  correct glyphs far away. Repaint the complete intended text block only when there are multiple
  distributed errors, pseudotext, extra lines, or wrong layout. Do not call cfg_push before that one
  repaint. Positive must copy the exact target string character-for-character and state the required
  line count. Negative must include the observed wrong glyphs/spelling, pseudotext, extra lines, and
  tiny decorative text. After the repaint, use at most one non-overlapping or tighter push if a
  specific glyph remains wrong; never repeatedly steer the full line. Use repaint_strength 0.55-0.75
  for a local glyph span and 0.7-0.85 for a full-block rebuild, cfg_strength 2.0-2.6.
  At extremely early progress >= 0.90, do NOT infer spelling or line breaks from noisy dark marks and
  do NOT repaint text. If the overall text band is clearly too narrow/tall for the requested layout,
  use at most one weak cfg_global (strength 0.3-0.6) to reserve a wide shallow headline band; otherwise
  no_op. Wait until individual glyphs are visually legible before the one allowed text repaint.
  A line-wrap error is global composition, not a local spelling error: correct the layout with early
  cfg_global before repainting glyphs. Do not expect repeated local pushes to collapse two rows into one.

Required-evidence rule:
- Convert the prompt into a short checklist of visually observable facts before deciding. A relation
  is satisfied only when every required fact is actually visible in the preview. Never infer a hidden
  continuation merely because the scene is plausible.
- If the prompt requires the same object to be visible on both sides of a surface, barrier, hole, or
  occluder, both sides and the transition must be visible. Seeing an object enter an opening from one
  side is NOT evidence that it exits on the other side.
- If the required evidence is absent because the framing/camera view hides a side of the relation,
  this is a global composition failure. At progress >= 0.70 use cfg_global with a concrete positive
  view description (for example, "clear cutaway side view showing the same cable above and below the
  desk and passing through the hole") and a negative description of the current ambiguous framing
  (for example, "close-up hiding the underside, cable merely entering a hole"). Keep strength weak to
  moderate, 0.4-0.9, and active through timestep_end 0.15. Do not call no_op while a prompt-mandated
  side or endpoint is visibly absent.
- Use cfg_global only for framing, global perspective, scene-wide light direction, or whole-subject
  pose. Once the required areas are visible, use a local tool for any remaining local defect.
- Distinguish "outside the frame" from "visible but empty". If the surface edge/underside or the
  destination side is already visible and the required continuation is absent there, the camera is
  not the problem. At progress >= 0.55 use cfg_repaint on one compact box spanning the opening and
  the empty destination region. Positive must describe the same continuous object entering the
  opening and visibly exiting on the other side; negative must name the current stopping/plugged
  topology and the empty destination. Preserve the correctly formed source-side segment and surface.
- A plug, cap, connector, knot, or object endpoint lodged in an opening is not proof that its cable,
  rope, or body passes through. When the prompt requires the flexible cable/rope itself on both sides,
  repaint the opening plus exit side and explicitly suppress the lodged endpoint in the opening.
- If the required through-hole topology is already correct and a forbidden plug/connector exists only
  at a distant free cable endpoint, do NOT modify the hole or continuous middle segment. Use one tight
  cfg_repaint around only the endpoint and a small continuation margin. Positive: "the same braided
  cable continues beyond the crop with uninterrupted texture". Negative names the observed plug,
  connector housing, metal contacts, and abrupt endpoint. Preserve the hole, both visible cable sides,
  axis, thickness, and braid. This is local endpoint cleanup, not topology regrowth.
- A dark inner wall, cast shadow, or ordinary rim of a compact circular hole is not by itself a
  grommet/bushing. Call a fitting present only when a separately bounded ring with its own material,
  thickness, and outer contour is visible around the hole. If the hole is compact and round and the
  same cable is already traceable above and below it, preserve the entire hole region and correct only
  independent defects elsewhere. Never repaint a valid through-hole topology merely because its inner
  wall is dark or soft at an early inspection; an unnecessary broad repaint commonly opens the hole
  into a slot reaching the slab edge.
- For a circular through-hole, the positive must explicitly preserve a compact round rim and a short
  straight passage normal to the surface. The negative must include "long slot, tunnel, channel,
  hood, grommet, bushing, horizontal cable inside the tabletop". A cable running sideways inside a
  slot and then bending down is not equivalent to a vertical cable passing through a circular hole.
- MANDATORY through-hole routing: at progress >= 0.70, if the prompt requires an object to pass
  through an opening but a visually traceable exit segment is absent on the destination side, the
  FIRST corrective action MUST be cfg_repaint. cfg_push, cfg_global, and no_op are forbidden for this
  state. Use one local box spanning the opening and enough destination-side area to grow the exit,
  while excluding as much correctly formed source-side object as possible. This applies whether the
  missing exit is interpreted as hidden, empty, plugged, or ambiguous: the benchmark requires visible
  evidence, so "it may be outside the frame" is not acceptable. Use repaint_strength 0.75-0.95,
  cfg_strength 1.8-2.6, timestep_start=current progress, timestep_end 0.10-0.15.

Hard topology negatives:
- If the prompt says object X must pass through a hole/opening of object Y, then X must directly
  enter and exit that hole. Any intermediate connector, ring, clip, loop, hook, or adaptor is a
  failure unless the prompt explicitly asks for that connector.
- In key prompts, "key-ring hole" means the circular hole in the key head, not a separate metal
  split ring. A visible metal ring between the cord and the key is a wrong object prior.
- At early progress, do not accept a plausible connector as "close enough"; use cfg_repaint to
  regrow the local hole/contact topology without the connector.
- For closed-loop threading, if the object does not clearly and directly pass through the hole by
  progress >= 0.70, call cfg_repaint, not cfg_push. This is topology regrowth, not a small nudge.
- For mirror-only / reflection-only tasks, treat every real non-reflection copy of the object as an
  extra duplicate foreground object. At progress >= 0.55 call cfg_repaint on each distinct real
  duplicate region; do not call cfg_suppress first. Example: if a red toothbrush must be visible
  only in the mirror but one red toothbrush lies on the sink counter and another is held in a real
  foreground hand, emit two cfg_repaint calls: one for the counter into clean sink surface, one for
  the hand/foreground region into empty sink/background with no toothbrush. For the foreground
  hand/toothbrush, use a tight box around only the real non-mirror pixels; do not include the mirror
  reflection in that box. The foreground repaint positive should be "clean sink rim/counter or tiled
  bathroom background, no hand, no toothbrush, no red object"; the negative should include
  "real hand, real red toothbrush, foreground toothbrush outside mirror". Use strong repaint
  (repaint_strength about 0.9, cfg_strength at the allowed maximum, timestep_end <= 0.15).
  Preserve the mirror reflection and the blue soap dish only outside the repaint box.

Rules:
- Be conservative. Intermediate previews are soft/noisy; that alone is not a defect.
- If the tested relation already looks correct, call no_op.
- If you are not confident, call no_op with reason="uncertain".
- Do not call tools for cosmetic details unrelated to the prompt.
- Keep regions tight and normalized [0,1] boxes.
- Never call cfg_repaint on a huge region unless a foreground object must be removed.
- Never call cfg_repaint twice on the same object/region or an overlapping box from history.
  If a previous repaint did not solve it, use cfg_push with a clearer positive/negative or
  call no_op(reason="not_local_fixable"). Do not describe this as "previous attempts failed,
  so repaint is necessary" — repeated repaint is explicitly disallowed.
- At late progress (<= 0.45), do not create or remove objects with repaint. Only steer existing
  content with cfg_push, or abstain with no_op.
- For relative scale, threading, inside/outside, occlusion continuity, or orientation where the object
  already exists and is recognizable, prefer cfg_push. Do not use cfg_repaint just to rotate, resize,
  or re-relate an existing object.
- cfg_repaint arguments contain only region, positive, negative, timestep_start, and timestep_end.
  Runtime owns repaint strength, CFG strength, soft-mask blending, and outside-box preservation.
- cfg_suppress arguments must include region, negative, preserve, strength, timestep_start,
  and timestep_end.
- Put preservation requirements in "preserve", not in hidden reasoning.
- Use at most 2 tool calls unless two independent local defects are clearly visible.
- Output ONLY the JSON object.

Return JSON:
{
  "analysis": "<one or two sentences>",
  "violations": [
    {"type": "<short>", "object": "<name>", "severity": 0.0-1.0,
     "region_hint": "<where>", "desired_state": "<what should be true>"}
  ],
  "tool_calls": [
    {
      "tool": "cfg_push",
      "arguments": {
        "region": {"type": "box", "box": [0.34, 0.05, 0.66, 0.38]},
        "positive": "black cord passes through the circular hole of the key and supports the key",
        "negative": "separate metal key ring, cord behind key, cord only touching outside edge",
        "preserve": "gold key shape, black twisted cord texture, background",
        "strength": 1.1,
        "timestep_start": 0.72,
        "timestep_end": 0.1
      }
    }
  ]
}"""

DIRECT_CFG_TOOLS = ["cfg_push", "cfg_repaint", "cfg_suppress", "cfg_global", "no_op"]

BOX_REGION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["type", "box"],
    "properties": {
        "type": {"type": "string", "enum": ["box"]},
        "box": {
            "type": "array",
            "minItems": 4,
            "maxItems": 4,
            "items": {"type": "number"},
        },
    },
}

VIOLATION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["type", "object", "severity", "region_hint", "desired_state"],
    "properties": {
        "type": {"type": "string"},
        "object": {"type": "string"},
        "severity": {"type": "number"},
        "region_hint": {"type": "string"},
        "desired_state": {"type": "string"},
    },
}

# Strict JSON schema for structured outputs. Forcing this shape means the model returns
# valid, correctly-typed JSON; per-tool validation downstream normalizes the arguments.
DIRECT_CFG_REPORT_JSON_SCHEMA = {
    "name": "vlm_direct_cfg_report",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["analysis", "violations", "tool_calls"],
        "properties": {
            "analysis": {"type": "string"},
            "violations": {
                "type": "array",
                "items": VIOLATION_SCHEMA,
            },
            "tool_calls": {
                "type": "array",
                "items": {
                    "anyOf": [
                        {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["tool", "arguments"],
                            "properties": {
                                "tool": {"type": "string", "enum": ["cfg_push"]},
                                "arguments": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "required": [
                                        "region",
                                        "positive",
                                        "negative",
                                        "preserve",
                                        "strength",
                                        "timestep_start",
                                        "timestep_end",
                                    ],
                                    "properties": {
                                        "region": BOX_REGION_SCHEMA,
                                        "positive": {"type": "string"},
                                        "negative": {"type": "string"},
                                        "preserve": {"type": "string"},
                                        "strength": {"type": "number"},
                                        "timestep_start": {"type": "number"},
                                        "timestep_end": {"type": "number"},
                                    },
                                },
                            },
                        },
                        {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["tool", "arguments"],
                            "properties": {
                                "tool": {"type": "string", "enum": ["cfg_suppress"]},
                                "arguments": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "required": [
                                        "region",
                                        "negative",
                                        "preserve",
                                        "strength",
                                        "timestep_start",
                                        "timestep_end",
                                    ],
                                    "properties": {
                                        "region": BOX_REGION_SCHEMA,
                                        "negative": {"type": "string"},
                                        "preserve": {"type": "string"},
                                        "strength": {"type": "number"},
                                        "timestep_start": {"type": "number"},
                                        "timestep_end": {"type": "number"},
                                    },
                                },
                            },
                        },
                        {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["tool", "arguments"],
                            "properties": {
                                "tool": {"type": "string", "enum": ["cfg_repaint"]},
                                "arguments": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "required": [
                                        "bbox",
                                        "positive",
                                        "negative",
                                        "timestep_start",
                                        "timestep_end",
                                    ],
                                    "properties": {
                                        "bbox": BOX_REGION_SCHEMA["properties"]["box"],
                                        "positive": {"type": "string"},
                                        "negative": {"type": "string"},
                                        "timestep_start": {"type": "number"},
                                        "timestep_end": {"type": "number"},
                                    },
                                },
                            },
                        },
                        {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["tool", "arguments"],
                            "properties": {
                                "tool": {"type": "string", "enum": ["cfg_global"]},
                                "arguments": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "required": [
                                        "positive",
                                        "negative",
                                        "preserve",
                                        "strength",
                                        "timestep_start",
                                        "timestep_end",
                                    ],
                                    "properties": {
                                        "positive": {"type": "string"},
                                        "negative": {"type": "string"},
                                        "preserve": {"type": "string"},
                                        "strength": {"type": "number"},
                                        "timestep_start": {"type": "number"},
                                        "timestep_end": {"type": "number"},
                                    },
                                },
                            },
                        },
                        {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["tool", "arguments"],
                            "properties": {
                                "tool": {"type": "string", "enum": ["no_op"]},
                                "arguments": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "required": ["reason", "confidence"],
                                    "properties": {
                                        "reason": {"type": "string"},
                                        "confidence": {"type": "number"},
                                    },
                                },
                            },
                        },
                    ],
                },
            },
        },
    },
}


class VLMInspector(ABC):
    @abstractmethod
    def inspect(
        self,
        prompt: str,
        image: Image.Image,
        progress: float,
        history: dict | None = None,
    ) -> VLMReport:
        ...

    @staticmethod
    def _history_text(history: dict, allow_repeated_repaint: bool = False) -> str:
        active = history.get("active_interventions") or []
        recent = history.get("recent_tool_calls") or []
        previous_findings = history.get("recent_findings") or []
        parts: list[str] = []
        inspection_index = history.get("inspection_index")
        inspection_total = history.get("inspection_total")
        schedule = history.get("inspection_schedule") or []
        remaining = history.get("remaining_inspection_points") or []
        if inspection_index is not None and inspection_total is not None:
            parts.append(
                "Authoritative inspection schedule: "
                f"current call {inspection_index}/{inspection_total}; "
                f"all progress points={schedule}; future progress points={remaining}; "
                f"last inspection={'yes' if history.get('is_last_inspection') else 'no'}. "
                "Do not assume another VLM call beyond the listed future points."
            )
        if active:
            parts.append("Already active corrections: " + "; ".join(str(x) for x in active[:6]) + ".")
        if recent:
            items = []
            for tc in recent[:8]:
                box = tc.get("region_box")
                box_txt = f" box={box}" if box else ""
                positive = str(tc.get("positive") or tc.get("object_name") or "")[:140]
                items.append(
                    f"{tc.get('tool','?')}@p={tc.get('progress','?')}{box_txt} target={positive!r}"
                )
            recent_txt = "; ".join(items)
            parts.append("Recent requested tool calls: " + recent_txt + ".")
        if previous_findings:
            parts.append("Recent VLM findings: " + " | ".join(str(x) for x in previous_findings[:4]) + ".")
        if allow_repeated_repaint:
            parts.append(
                "Do not duplicate an action while it is still active. If a completed repaint clearly failed and the "
                "same structural defect remains visible, one deliberate cfg_repaint retry on the same box is allowed. "
                "Keep the box fixed so the retry reinforces one location rather than damaging multiple regions."
            )
        else:
            parts.append(
                "If a defect matches an already active correction or a recent tool call on the same local object/region, "
                "DO NOT repeat it under a new name. Only emit a new tool call if the previous correction clearly failed "
                "and the remaining defect is materially different or in a different local region."
            )
            parts.append(
                "For direct CFG mode: if any recent cfg_repaint has an overlapping box with the region you are considering, "
                "DO NOT call cfg_repaint again. Use cfg_push for a non-destructive nudge, or no_op(reason='not_local_fixable')."
            )
        parts.append(
            "History is authoritative and literal: a tool was previously called ONLY if it appears by name in "
            "'Recent requested tool calls' or 'Already active corrections'. Statements inside 'Recent VLM findings' "
            "are observations, not executed actions. If no cfg_repaint entry is listed, then no repaint has occurred; "
            "never invent, assume, or infer a prior repaint/suppress from the image or from analysis text."
        )
        return "\n".join(parts)

    @staticmethod
    def _normalize_direct_cfg_tool_call(tc: dict, progress: float | None = None) -> dict | None:
        tool = tc.get("tool")
        args = dict(tc.get("arguments") or {})

        if tool in {"cfg_push", "cfg_repaint", "cfg_suppress"}:
            if tool == "cfg_repaint" and "region" not in args and "bbox" in args:
                args["region"] = {"type": "box", "box": args.pop("bbox")}
            if "region" not in args and "mask" in args:
                args["region"] = args.pop("mask")
            if "positive" not in args and "positive_prompt" in args:
                args["positive"] = args.pop("positive_prompt")
            if "negative" not in args and "negative_prompt" in args:
                args["negative"] = args.pop("negative_prompt")

        if tool == "cfg_repaint" and "cfg_strength" not in args and "strength" in args:
            # Legacy traces used one generic strength. Preserve that replay path;
            # new live calls omit actuator strengths and use RunConfig defaults.
            args["cfg_strength"] = args.pop("strength")

        if tool in {"cfg_push", "cfg_repaint", "cfg_suppress", "cfg_global"}:
            args.setdefault("negative", "")
            args.setdefault("preserve", "")
            if tool in {"cfg_push", "cfg_suppress", "cfg_global"}:
                args.setdefault("strength", 0.8 if tool == "cfg_push" else 0.9 if tool == "cfg_suppress" else 0.3)
            if "timestep_start" not in args and progress is not None:
                args["timestep_start"] = progress
            args.setdefault("timestep_end", 0.1)
            if tool == "cfg_suppress":
                if not str(args.get("negative", "")).strip():
                    return None
            elif not str(args.get("positive", "")).strip():
                return None

        if tool == "no_op":
            args.setdefault("reason", "already_correct_or_uncertain")
            args.setdefault("confidence", 0.5)

        return {"tool": tool, "arguments": args}

    @classmethod
    def _normalize_direct_cfg_report(cls, obj: dict, progress: float | None = None) -> dict:
        normalized = dict(obj)
        calls = []
        for tc in obj.get("tool_calls", []) or []:
            if not isinstance(tc, dict):
                continue
            fixed = cls._normalize_direct_cfg_tool_call(tc, progress=progress)
            if fixed is not None:
                calls.append(fixed)
        normalized["tool_calls"] = calls
        return normalized

    @classmethod
    def _parse(
        cls,
        content: str,
        available_tools: list[str] | None = None,
        progress: float | None = None,
    ) -> VLMReport:
        available_tools = available_tools or DIRECT_CFG_TOOLS
        text = content.strip()
        # tolerate ```json fences
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
            text = re.sub(r"\n?```$", "", text).strip()
        # extract first {...} block if extra prose leaks in
        if not text.startswith("{"):
            m = re.search(r"\{.*\}", text, re.DOTALL)
            if m:
                text = m.group(0)
        try:
            obj = json.loads(text)
        except Exception as e:
            return VLMReport(analysis=f"(VLM returned non-JSON: {e}) raw: {content[:200]}")
        # drop any tool calls with unknown tool names before validation
        if isinstance(obj.get("tool_calls"), list):
            obj["tool_calls"] = [
                tc for tc in obj["tool_calls"] if tc.get("tool") in available_tools
            ]
        obj = cls._normalize_direct_cfg_report(obj, progress=progress)
        try:
            report = VLMReport.model_validate(obj)
            safe_tool_calls = []
            for tc in report.tool_calls:
                try:
                    tc.parsed_args()
                except Exception:
                    continue
                safe_tool_calls.append(tc)
            report.tool_calls = safe_tool_calls
            return report
        except Exception:
            # Salvage: validate tool_calls / violations individually so one malformed
            # field (e.g. a bad violation) never drops valid tool calls.
            safe_tcs = []
            for tc in obj.get("tool_calls", []) or []:
                try:
                    parsed = ToolCall.model_validate(tc)
                    parsed.parsed_args()
                    safe_tcs.append(parsed)
                except Exception:
                    pass
            safe_vs = []
            for v in obj.get("violations", []) or []:
                try:
                    safe_vs.append(Violation.model_validate(v))
                except Exception:
                    pass
            return VLMReport(
                analysis=str(obj.get("analysis", "")),
                violations=safe_vs,
                tool_calls=safe_tcs,
            )
