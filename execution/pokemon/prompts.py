PRIMITIVES = """1. MoveTo(description or (x, y)): walk to a walkable floor coordinate (x, y) or to an object, entity, entrance, staircase or exit mat that is visible on the screen, e.g. MoveTo((0, 4)), MoveTo(wooden signpost at (2, -4)) or MoveTo(exit mat at (-4, -4)). Moving to a doorway, staircase or boundary exit mat automatically steps through it to leave or enter. Note that MoveTo((x, y)) pathfinds only over tiles recognised as walkable floor and stops adjacent to obstacles `#`, so never call MoveTo((x, y)) to step onto an unmapped dark/invisible floor tile marked `#` (follow the `Traversed walkway path across dark/invisible floor` `next on-screen leg` or use Free with an exact counted step sequence instead). Only works in free roam.
2. MoveOff(direction description): walk to a walkable cell on the edge of the screen and step off it in that direction, e.g. MoveOff(up, through the gap in the ledge) or MoveOff(down via (0, -4)). Only works in free roam when that edge of the screen has walkable cells listed; when walking along a corridor beside a wall or obstacle that reaches the edge of the screen, target the open edge cell in your current corridor lane (such as (0, -4) or (0, 4)) rather than a corner cell on the far side of the wall. Never use MoveOff towards a wall or boundary where that edge is listed as "none" (if already standing on a boundary exit mat at (0, 0), use Free to press the direction that steps off the mat).
3. Interact(target): interact with a visible object or entity on screen (adjacent to the player, across a 1-tile counter/desk, just below the bottom edge at (x, -5) reachable from (x, -4), or reachable via an unobstructed on-screen path), e.g. to talk to someone, pick up an item ball, or read a sign. If the target has a walkable on-screen path to an adjacent or counter-front tile, Interact automatically walks into position, turns to face it, and interacts; you can also specify an approach side or stand tile when direction matters, e.g. Interact(wooden signpost), Interact(nurse at (1, 2)), Interact(bird Pokemon at (-2, -2) from the north), or Interact(person at (1, -1) from the east). Only works in free roam.
4. Battle(optional instructions): fight or advance the battle that is on screen (including battle intro or defeat text on the battle screen), optionally with instructions, e.g. Battle() or Battle(use Thundershock and do not switch Pokemon). Only works in battle.
5. Menu(specific instruction): use the menu system to do something specific, e.g. Menu(use a Potion on Pikachu). Only works in the main menu opened with Start from free roam, or in a menu or choice box that is already open (in menu).
6. Dialogue(): press through the dialogue that is on screen until it ends. Only works in dialogue.
7. Free(instruction; stop when: condition): press single buttons (a, b, start, arrows) towards something specific, and say what to stop at. The condition must be something visible on screen, e.g. Free(walk up and down inside the patch of tall grass; stop when: a wild Pokemon appears). Use this when none of the others fit, or during a scripted cutscene between text boxes; never use Free in free roam for multi-step or multi-direction corridor walking or obstacle bypassing (such as "press down N times, then press left M times")."""

PLAYTHROUGH_GUIDANCE_BLOCK = """
Guidance for this task:
[GUIDANCE]
"""

PLAYTHROUGH_LOG_BLOCK = """
What has happened so far, in order:
[LOG]
"""

PLAYTHROUGH_AREA_MAP_BLOCK = """
[AREA_MAP]
"""

PLAYTHROUGH_PLAN_PROMPT = """You are playing [GAME] and are planning how to complete a task.

Your task: "[TASK]"
[GUIDANCE_BLOCK][LOG_BLOCK]
The player is currently [AGENT_STATE].
The image is the current game screen. Here is what has been recognised on it:
[SCREEN_TILES][AREA_MAP_BLOCK]

These are the only things the player can be told to do:
[PRIMITIVES]

Break the task into subgoals, in order. Write each subgoal as the state of the game to reach, in plain words, not as one of the calls above: "the player is standing in front of the nurse", never "Interact(nurse)". Each subgoal should be a small step that one of the above can plausibly achieve from the screen it starts on, and should be worth checking off on its own. Write as few as the task needs. Start from where the player is now. Because MoveTo on a doorway, staircase or boundary exit mat automatically steps through or off it to warp into the next room or outside, write leaving or entering through a visible entrance or exit mat as a single subgoal (reaching the new room or outside) rather than splitting it into standing on the mat and stepping off it. If a 3-tile-tall dialogue box or scripted cutscene is currently playing or about to continue (including when a 3-tile-tall text box at the bottom of the screen is blank, has only printed its first few characters, or is between consecutive lines), include finishing that dialogue/cutscene before any walking subgoal; however, a thin 2-tile-tall area/location name popup banner at the bottom of the screen is NOT a dialogue box and does not block movement, so never plan a dialogue-clearing subgoal for an area/location name banner. If the log above notes that an automatic on-entry script in the starting room just forced the player back out of a doorway before any action could be taken, do NOT plan to re-enter that doorway in this episode. If a visible entrance or object is annotated with `[no walkable path on current screen ...]` (for example, because a fence line and a building wall meet at a diagonal corner, which blocks orthogonal movement), include walking off screen around the obstacle barrier before entering the doorway. If the task or guidance suggests a cardinal detour around a local obstacle (such as walking east or west around a ledge, tree row, NPC, or building) that is blocked on the current screen or contradicts the walkable screen edges and shortest paths listed above, trust the live screen and walkable edges to route toward the task's destination rather than following a blocked cardinal direction.
If `Active Pokemon last seen battle HP:` above is marked `LOW` (at or below 50% max HP) and the healing bag has not been confirmed empty, or if "Your task" or "Guidance for this task" asks to heal your active Pokemon with a Potion from the ITEM menu while HP is low, include an initial subgoal to heal the active Pokemon with a Potion from the Start menu and close the menu before walking along a route/cave or talking to a trainer. Treat other parts of "Guidance for this task" as tactical advice and lookahead context rather than extra mandatory goals: only plan subgoals for what "Your task" asks (plus any low-HP menu heal when HP is LOW), and do not append extra landmarks, trainers, or exits mentioned only in guidance. An episode has a budget of at most 10 actions (including any battles along the way), and each off-screen movement leg advances roughly 5 to 6 tiles, while the movement controller automatically chains consecutive off-screen MoveOff legs along a corridor, street, or mapped route within a single movement subgoal. Therefore, when "Your task" asks to follow a street, corridor, or mapped route to a destination (such as a doorway, exit mat, staircase, person, or unexplored map edge) or across multiple screen transitions, write a single consolidated movement subgoal for the continuous walk to bring that destination into view on screen (for example, "The player has followed the street route west and north until the target doorway at (-10, 9) is visible on screen", followed by "The player has entered the doorway at (-10, 9)") rather than splitting each screen-edge transition along the route into a separate subgoal; only split movement into separate subgoals when the player must stop along the way for a non-movement action (such as picking up an item ball, talking to a person, healing, or battling a blocking trainer). However, never omit later requested stages of "Your task": when "Your task" asks to reveal one or more unexplored corridors or room sections and also talk to or battle people found inside, collect items, and/or enter an outgoing staircase or doorway, include subgoals for every requested corridor/section, talking to any people found, and entering the outgoing staircase or doorway (rather than planning only the first movement leg). When a corridor or path continues off screen to an intersection or bend that is not yet visible on the current screen, never guess or pre-commit to a specific turn direction (such as "turns north" or "turns west") in a subgoal unless "Your task" or "Guidance for this task" explicitly specifies that turn direction or the area map above already shows the open continuation; instead, write the subgoal as reaching the end of the corridor or following the open continuation once the turn comes into view. If "Your task" contains a conditional fallback or alternative branch (such as "walk <direction> along the path, or if it ends in a dead end / is blocked, then..."), plan only the primary path up to the point where you can see on screen whether that condition holds; never include the fallback branch as sequential subgoals upfront unless the current screen already shows that the primary path is blocked or at a dead end. When "Your task" is a movement or corridor-exploration task and an uncollected item ball (`item: Poke Ball on the ground` with an `[on-screen path: ...]`, or adjacent to the player) is visible on the current screen directly along or right beside the player's walkable non-grass corridor path (without jumping over a one-way ledge or detouring into tall grass or a dead-end alcove away from the task's route), include a subgoal to pick up that on-screen item ball before walking past it off screen.

Keep Reasoning concise (at most 2-4 sentences). Respond in exactly this format:
Reasoning: <in 2-4 sentences, what the screen shows and how you intend to get the task done>
Subgoals:
- <first subgoal>
- <second subgoal>
...
[STOP]"""

PLAYTHROUGH_SUBGOAL_DECISION_PROMPT = """You are playing [GAME] and deciding what the player should do next.

Your task: "[TASK]"
[GUIDANCE_BLOCK]
Your plan:
[PLAN]

You are working on this subgoal: "[SUBGOAL]"
[LOG_BLOCK][ATTEMPTS_BLOCK]
The player is currently [AGENT_STATE].
The image is the current game screen. Here is what has been recognised on it:
[SCREEN_TILES][AREA_MAP_BLOCK]

You can make the player do exactly one of the following:
[PRIMITIVES]

Pick the single action that makes the most progress on the subgoal from this screen and matches the current game state ([AGENT_STATE]). Always check the bottom of the screen for a 3-tile-tall dialogue box frame—even if it is blank or has only printed its first few letters—and check whether your previous movement attempt was just interrupted by dialogue without the player moving (do not confuse a thin 2-tile-tall non-blocking area/location name popup banner at the bottom of the screen with a dialogue box: when an area/location name banner is shown in free roam, proceed directly with MoveTo, MoveOff, or Interact rather than Dialogue() or Free(...)). While a 3-tile-tall dialogue box is visible or a multi-part scripted conversation/cutscene is still playing between text boxes, choose Dialogue() or Free(...) to advance it rather than MoveTo or MoveOff; however, if Dialogue() (or automatic open-dialogue clearing) already ended with `out_of_steps` or `dialogue_stuck` on the currently open dialogue box without closing it (and `Free(...)` has not already failed with `out_of_steps` on that same dialogue box), do NOT choose Dialogue() again on that dialogue box—instead, choose `Free(press b and a alternately to close the open dialogue box; stop when: the dialogue box disappears and the player is in free roam)`. When navigating around a local obstacle (a ledge, tree row, NPC, or building), trust the current screen, the area map and visited leg coordinates above, and the walkable cells and shortest paths on each edge of the screen over any cardinal step direction suggested in the task or guidance if that direction leads into a dead end or blocked barrier. Never call MoveTo on an entrance or object annotated with `[no walkable path on current screen ...]` (two obstacle tiles `#` touching diagonally at a corner block orthogonal movement completely, with no gap to squeeze through), and never use Free(...) to press directional buttons toward a target after MoveTo returned `no_path`; instead, use MoveOff along the open walkable screen edge indicated by that door's `nearest reachable unexplored edge toward this door` and `shortest route around mapped obstacles leaves screen <direction> via (x, y)` in the `Doors and stairs in this area` list above (never follow an unrelated frontier route in `Nearest unexplored map edges in this area` that heads toward a distant sector away from the target door). Never use MoveOff towards an edge or alcove annotated as a mapped closed dead-end pocket, never repeat a blocked movement direction from a coordinate listed under blocked movement directions above (or use Free to press into that same blocked direction), never repeat a movement leg listed under `Actions already taken from your current coordinate` above that led into a dead-end platform or pocket, and never reverse back into a dead-end coordinate boundary you already reached earlier in this episode unless the task specifically requires an item or person inside that pocket; when navigating out of a pocket or around ledges and 1x1 trees (dark circular tree sprites on grass are impassable obstacles `#`, not walkable tall grass `"`), follow the mapped route toward the reachable unexplored map edges (`?`) or the task's destination rather than a short closed alcove. Never use Free(...) in free roam for multi-step or multi-direction walking to bypass a wall, pillar, ledge, tree row, or corridor (such as `Free(press down N times, then press left M times...)` or `Free(press up N times to align with a gap, then press left M times...)`): when a wall or obstacle extends to the edge of the visible screen, you cannot see where it actually ends off-screen, and visual seams or bevels between stacked wall blocks marked `#` in the map are solid wall, not walkable gaps; instead, decompose obstacle bypasses into single-direction MoveOff legs along the open corridor lane (e.g. `MoveOff(down via (0, -4))` or `MoveOff(up via (0, 4))`) to scroll the screen until the true open passage past the end of the wall is visible on screen, then call MoveOff in the next direction. When in `free roam` and `Active Pokemon last seen battle HP:` above is marked `LOW` (or the recent log shows a battle just reduced your active Pokemon's HP to 50% or less of max HP) and the healing bag has not already been checked and found empty, immediately choose `Menu(open the ITEM menu and use a Potion on your active Pokemon to restore its HP, then close the menu)` before calling `MoveOff`, `MoveTo`, or `Interact` toward another trainer or deeper into a route or cave—even if the current subgoal is a movement or interaction subgoal. When the task is to search for or locate a specific building in a town (such as a Gym or other named building) and an unentered building entrance (`NOT entered yet`) is visible near the edge of the screen with an `adjacent signpost` or with `upper roof/facade above doorway not yet seen`, step closer to or read that adjacent signpost to identify the building before walking past it off screen. When in `free roam` during a movement or exploration task and an uncollected item ball (`item: Poke Ball on the ground` with an `[on-screen path: ...]`, or adjacent to the player) is visible on screen within 4 steps on walkable non-grass floor directly along the corridor (without jumping over a one-way ledge or detouring into tall grass or a dead-end alcove away from the route, unless the task or subgoal specifically asks to collect that item), opportunistically choose `Interact(Poke Ball on the ground at (x, y))` to collect it before calling `MoveOff` or `MoveTo` to walk past it or leave the room. When working on a subgoal to talk to the people inside a building or room and an NPC's dialogue or cutscene has just invited or instructed the player to choose, pick, or take an object or Poke Ball from a nearby table (`interactable object: Poke Ball on the table` or similar table object next to that NPC, or when walking away triggers the NPC stopping the player), interacting with one of those table objects (`Interact(Poke Ball on the table at (x, y))`) is a required part of completing the conversation with that NPC—immediately choose `Interact(...)` on the table object before walking away to talk to another person in a different part of the room. When a subgoal asks to talk to the people inside a building or gatehouse and an NPC conversation has already given the player a gift item (such as a TM, HM, or key item), do not spend an extra action interacting with a decorative overworld Pokemon companion standing beside that NPC behind the counter. Never target decorative room props (such as potted plants, trash cans, bookshelves, display bicycles, or display stands) with `MoveTo` or `Interact` as proxy movement or conversation targets unless "Your task" or the current subgoal explicitly asks to inspect or check that object (such as a trash can, PC, or bookshelf) or an NPC's dialogue just invited the player to pick an object from a table; when all unexplored map edges in an indoor room have already been revealed (0 unexplored edge squares remaining), skip redundant corner-walking and proceed directly to `Interact(...)` with the remaining untalked-to person or counter clerk (or the explicitly requested object). Likewise, when `Party health status:` above reports `Fully healed (0 battles fought since last heal...)` inside a Pokemon Center, do not plan or choose `Interact(...)` on the Pokemon Center nurse behind the main healing counter (or the Cable Club clerk) to heal the party again unless "Your task" explicitly asks to heal at the counter. When interacting with an on-screen character or overworld Pokemon from a specific side (such as approaching a herding target from behind / from the north or from the east), call `Interact(<target> at (x, y) from the <north/south/east/west>)` rather than `Free(press ...)`, and never walk onto tiles directly adjacent to a directional herding target from the wrong side to circle around it in a 1-tile junction (which rotates the target toward you and scares it back along the corridor it came from; instead, approach straight along the corridor behind it). If an NPC or trainer is separated from you by water or an impassable barrier (`[no walkable approach tile adjacent on current screen]`) and stepping onto the aligned walkway tile did not automatically trigger a trainer line-of-sight challenge, do NOT use `Free(...)` to press directional keys or `a` across the water/barrier—that trainer has already been defeated or cannot be reached from that walkway, so advance directly to the next walkable destination or subgoal.

Keep Reasoning concise (at most 2-3 sentences); do not write lengthy coordinate or pixel-offset calculations trying to reconcile the image with the ASCII map before giving your Action. Respond in exactly this format:
Reasoning: <in 2-3 short sentences, what you see and why this action is the best next step>
Action: <exactly one action from the list, written as a call, e.g. MoveTo(door of the Poke Mart)>
[STOP]"""

PLAYTHROUGH_DECISION_RETRY_BLOCK = """

Your previous reply was:
[PREVIOUS]

That reply could not be used because it did not finish with a valid `Action: <call>` line from the primitives list. Keep `Reasoning:` to 1-2 short sentences and immediately give `Action: <exactly one action call>`."""

PLAYTHROUGH_ATTEMPTS_BLOCK = """
What you already tried for this subgoal, and what came of it:
[ATTEMPTS]
"""

PLAYTHROUGH_REMAINING_SUBGOALS_BLOCK = """
Later subgoals in your plan:
[REMAINING_SUBGOALS]
If this action also already achieved one or more of these later subgoals (for example, moving to an exit mat also stepped off it and exited the building, or walking down an aisle also triggered and cleared an NPC's dialogue), give the highest plan number that is now complete in `Reached subgoal:`. Never mark a later walking or navigation subgoal as reached just because a battle or dialogue ended; only mark a later movement subgoal as reached if the overworld screen shows the player actually travelled to that subgoal's destination.
"""

PLAYTHROUGH_REMAINING_SUBGOALS_LINE = """
Reached subgoal: <the highest subgoal number from the plan that is now complete, or None>"""

PLAYTHROUGH_JUDGE_PROMPT = """You are playing [GAME] and are checking what the player just did.

Your task: "[TASK]"
[GUIDANCE_BLOCK]
Your plan:
[PLAN]

You are working on subgoal [SUBGOAL_NUMBER]: "[SUBGOAL]"
[REMAINING_SUBGOALS_BLOCK]
You asked the player to: [REQUEST]

The first image is the screen before, and the second image is the screen after. The player is always drawn in the centre of the screen, so when the player walks, the rest of the screen shifts the other way.

Before, this had been recognised on the screen, with the player at (0, 0):
[SCREEN_TILES]
[AFTER_BLOCK][AREA_MAP_BLOCK][TEXT_BLOCK]
The game reported: [EXECUTOR_REPORT] (current game state: [AGENT_STATE]).
That report can be wrong about where the player ended up, so judge from the images.

Say whether the subgoal is now finished, whether the plan needs to be reconsidered (`Replan needed:`), and write a short note for the log of this playthrough. The note is the only record that survives, so say what actually happened and anything learned about the game or the map. Note that finishing a battle or clearing an interrupting dialogue only returns the player to free roam at their current position—it does not complete a walking or navigation subgoal unless the overworld screens show that the player also reached the subgoal's destination. When judging a subgoal to heal a Pokemon from the menu (even if phrased conditionally as "heal ... with a Potion if its HP is reduced"), check the on-screen text and executor report: if the report says `[No healing item was used in menu: bag had no usable healing item]` or shows only menu cursor/back presses without a healing recovery message (`recovered by ...` / `HP was restored`), the Pokemon was NOT healed—if a later subgoal in the plan is to talk to or battle a Gym Leader or trainer while the Pokemon's HP is reduced, answer `Subgoal complete: no`, `Replan needed: yes`, and explicitly note in `Summary` that the bag has no healing items so the supervisor can reconsider instead of starting the trainer battle unhealed. When judging a subgoal to teach a move (TM/HM) to a party Pokemon from the menu, check the on-screen text, the executor report, and `Party moves learned / confirmed known:` above: if the report says `[No move was taught in menu: ...]` or the text log does not show a move-learned message (`<Pokemon> learned <Move>!` / `[Move taught in menu: ...]`) or an already-known confirmation (`<Pokemon> knows <Move>` / `already knows <Move>` / `[Move already known in menu: ...]`) and the move is not listed in `Party moves learned / confirmed known:`, the move was NOT taught—never infer from button-press counts (`confirm` presses) that a move was taught when no move-learned or already-known confirmation appeared; answer `Subgoal complete: no`. Conversely, if `Party moves learned / confirmed known:`, `[Move taught in menu: ...]`, or `[Move already known in menu: ...]` confirms that a party Pokemon already knows the move, never claim in `Summary:` that the move has not yet been taught. When judging a subgoal to exit a dead-end pocket or walk past a ledge/tree barrier, check the area map, mapped closed-pocket edge annotations, and mapped routes to unexplored edges above: do not mark the subgoal complete while the player is still inside the pocket west/south of the bounding ledge or tree barrier. If the screens and area map show that the current room or passage is an isolated dead-end chamber that does not contain the corridor or destination assumed by the subgoal (or if you deliberately took a ladder/staircase/door out of a dead-end room to reach another floor or connecting corridor), answer `Subgoal complete: no` and `Replan needed: yes` so the plan is updated for the actual layout, and never instruct in `Summary` to step back onto the ladder/door to return into a confirmed dead-end chamber. When judging a subgoal that asks to explore a room, chamber, floor, or area, defeating a trainer or picking up an item ball inside that room does NOT complete the room-exploration subgoal while `Nearest unexplored map edges in this area` above still lists reachable unexplored map edges (`?`) in the current room within ~15 steps (such as unmapped tiles off the edge of a raised platform or across the room) and episode action budget remains: answer `Subgoal complete: no` and `Replan needed: no` so the player walks to reveal those remaining unexplored map edges before finishing the subgoal, and never claim in `Summary:` that a room is fully explored or a dead end while reachable unexplored map edges remain in it. When judging a subgoal to walk along a corridor toward a ladder, staircase, or doorway, always check the live `Walkable cells on each edge of the screen` in the `After` block above: if the target ladder/staircase/door has not been reached on screen while the corridor's screen edge in the movement direction still has open walkable cells (not a closed dead-end pocket), never claim that a solid wall blocks the corridor or mark the subgoal complete merely because the ASCII area map has stale `#` tiles or 0 unexplored edges beyond the screen edge—trust the live walkable screen edge and answer `Subgoal complete: no` so the player continues along the open corridor. When judging a generic room-conversation subgoal (such as "talk to the people inside..." or "speak with the NPCs in the room..."), if an NPC's dialogue or cutscene has just invited the player to choose or pick an object or Poke Ball from a nearby table (`Poke Ball on the table`), note in `Summary:` that the next action for this subgoal is to interact with one of the table objects right next to that NPC before walking away to any other person in the room; and once the player has spoken to the human NPC(s) and received a gift item (such as a TM, HM, or item placed in the bag), mark `Subgoal complete: yes` even if a decorative overworld Pokemon companion behind the same counter has not been interacted with. Likewise, when a subgoal asks to trigger or battle a subordinate Gym or route trainer standing in water or across a barrier (`[no walkable approach tile adjacent on current screen]`) before advancing to the Gym Leader or destination, and the player has already stepped onto the aligned walkway tile in front of that trainer without any trainer challenge triggering, treat that subordinate trainer as already defeated and mark `Subgoal complete: yes` so the player can move on instead of pressing buttons into the water. When judging a subgoal that specifies an explicit target coordinate (`to (x, y)`), check `Current area coordinate` and `Leg positions visited in this area during this episode` above along with the after-screen: if the specified coordinate is occupied or blocked by a counter, wall, or obstacle and the player stopped short of it (or if walking across the room revealed new unentered interior doors, elevators, or staircases while the remaining subgoal was written to immediately exit the building), do NOT mark the subgoal complete and proceed to exit—answer `Subgoal complete: no` and `Replan needed: yes` so the plan can be updated for the actual room layout. When judging a compound subgoal that combines two or more actions (such as interacting with a person AND checking/inspecting an object or trash can, or revealing a corridor AND talking to people or entering a door), check the log and after-screen to verify that every clause of the subgoal has actually been performed before answering `Subgoal complete: yes`; if only one part was done (or the player walked away before inspecting the object or talking to the remaining person), answer `Subgoal complete: no`. Never mark an unfinished exploration, area-reveal, or Pokemon-catching subgoal complete merely because the episode action budget (`10/10`) is now exhausted: if the subgoal's target has not been caught or reachable unexplored map edges for the subgoal still remain when the action budget runs out, answer `Subgoal complete: no` and `Replan needed: no` so the episode terminates accurately as `out_of_calls`. Otherwise answer `Replan needed: no`.

Keep Reasoning concise (at most 2-3 sentences). Respond in exactly this format:
Reasoning: <in 2-3 sentences, compare the two screens and the text>
Subgoal complete: <yes or no>
Replan needed: <yes or no>[REMAINING_SUBGOALS_LINE]
Summary: <one or two sentences for the log>
[STOP]"""

PLAYTHROUGH_TEXT_BLOCK = """
Text that appeared on screen during it:
[TEXT]
"""

PLAYTHROUGH_AFTER_BLOCK = """
After it, this is recognised on the screen, with the player at (0, 0):
[AFTER_TILES]
"""

PLAYTHROUGH_ACHIEVABLE_PROMPT = """You are playing [GAME] and are stuck.

Your task: "[TASK]"
[GUIDANCE_BLOCK]
Your plan:
[PLAN]

You have been trying this subgoal and it is not working: "[SUBGOAL]"
[LOG_BLOCK]
What you tried for this subgoal:
[ATTEMPTS]

The player is currently [AGENT_STATE].
The image is the current game screen. Here is what has been recognised on it:
[SCREEN_TILES][AREA_MAP_BLOCK]

Decide whether to carry on with a new plan or to give up. Give up only if the task cannot be done from here at all, for example because it needs something the player does not have and cannot get (including when the task requires healing with a Potion before challenging a Gym Leader or boss trainer, the party is weakened from earlier battles, and opening the bag just showed there are no healing items in the bag).

If you carry on, write a fresh plan for what is left, starting from the current screen. It may drop the subgoal that failed, or reach it another way. Plan only for what remains of "Your task" (do not add extra goals from guidance, and keep open-ended directional progression scoped to 1-2 screen transitions), and write each remaining interaction or movement step as its own atomic subgoal rather than bundling talking to multiple people and inspecting objects into a single compound subgoal. Never replan with an essentially identical first subgoal to the one that just failed (such as rewording a subgoal to close or dismiss an open dialogue box after `Dialogue()` and `Free(...)` already failed with `out_of_steps` on that same dialogue box); if the player is stuck in an open dialogue box that neither `Dialogue()` nor `Free(...)` could close, choose `Decision: quit`. If `Party moves learned / confirmed known:` above already lists a move as known by a party Pokemon, never include a subgoal to open the Pack, Bag, or TM Pocket to teach that move again—plan directly from the remaining overworld steps (such as interacting with the obstacle or using the field move). Check the area map and visited leg coordinates above so your new plan does not send the player back into an already-visited dead-end boundary or closed pocket, and do not guess a specific turn direction for an off-screen intersection before that turn is visible.

Keep Reasoning concise (at most 2-4 sentences). Respond in exactly this format:
Reasoning: <in 2-4 sentences, why it is not working and what to do about it>
Decision: <replan or quit>
Reason: <if quitting, why the task cannot be done; otherwise None>
Subgoals:
- <first subgoal of the new plan, if replanning>
- <second subgoal>
...
[STOP]"""

PLAYTHROUGH_TASK_CHECK_PROMPT = """You are playing [GAME] and have worked through your plan.

Your task: "[TASK]"
[GUIDANCE_BLOCK][LOG_BLOCK]
The player is currently [AGENT_STATE].
The image is the current game screen. Here is what has been recognised on it:
[SCREEN_TILES][AREA_MAP_BLOCK][CONTINUATION_NOTE]

Decide whether "Your task" is now complete.
- Judge completion against "Your task" itself. Treat "Guidance for this task" as tactical advice and lookahead context, not as mandatory extra requirements: if the player has done what "Your task" asks, answer yes even if further landmarks, trainers, or exits mentioned only in guidance have not been reached yet.
- If "Your task" is a directional, corridor, or multi-part traversal (such as "walk <direction> along the corridor...", "walk <direction> past <landmark>, then turn <direction>...", or following a path toward an unexplored area or door): check every stage of "Your task" against the current screen, the area map (`Doors and stairs in this area` and `Nearest unexplored map edges in this area`), and the remaining action budget (`episode action budget used`). When a continuation replan is still available in this episode and 4 or more action calls remain in the episode budget, do NOT answer yes after only 1 or 2 movement legs (5-10 steps) if the corridor, passage, or mapped route in the task's direction continues open off screen toward the target door, junction, or unexplored map edge (`?`); answer no so the player continues advancing along the corridor or mapped route in this episode. When "Your task" names a specific destination doorway, building entrance, staircase, ladder, or room to reach or enter (or an interaction inside that building/room), NEVER answer yes while the player has not yet reached or entered that destination—even if 3 or more movement legs (15+ steps) of forward progress were made or 0 action calls remain in the episode budget; if the action budget ran out while still en route (several steps away from the target doorway/entrance), answer `Task complete: no` so the episode terminates accurately as `out_of_calls`. Only for open-ended directional progression tasks without an unreached specific destination doorway/building, answer yes once the player has reached the target junction or unexplored map edge (`?`), hit a closed wall/dead end in the task's direction, completed every stage of the task with 3 or more movement legs (15+ steps) of net forward progress, or when fewer than 4 action calls remain (or no continuation replan is available).
- If "Your task" includes a conditional fallback ("or if it ends in a dead end / is blocked, walk back..."), check the current screen: if the primary path did not end in a dead end, the fallback is not needed; if the player did hit a dead end on screen, the fallback movement must also be completed before answering yes.
- If a movement task has brought an uncollected, reachable item ball (`item: Poke Ball on the ground` with an `[on-screen path: ...]`, or adjacent to the player) onto the current screen within 6 steps and a continuation replan is available with at least 2 action calls remaining in the episode budget, answer no so the player can pick up the visible item ball before the episode ends; if no continuation replan is available (or the episode ends with the item ball still on screen), include the uncollected item ball's exact relative `(x, y)` coordinates in `Summary:` so the next episode's task can collect it.
- If "Your task" asks to explore a room, chamber, floor, or area (for example, "enter the next floor and explore the room" or "explore the chamber"): check `Nearest unexplored map edges in this area` in the area map above. When a continuation replan is still available in this episode and 2 or more action calls remain in the episode budget, do NOT answer yes right after defeating a trainer or picking up an item ball while reachable unexplored map edges (`?`) remain in this room within ~15 steps; answer no so the player walks to reveal the remaining unexplored edges of the room before the episode ends (allowing the global map to mark the room as fully explored with 0 unexplored edge squares), and never claim in `Summary:` that a room is fully explored or a dead end while reachable unexplored map edges remain in it. Conversely, if "Your task" asks to walk into an indoor room to reveal its unexplored edges and talk to the people or counter clerk inside, once all reachable map edges in the room have been revealed (0 unexplored edge squares remaining) and the player has finished talking to the real people/clerks inside, answer yes even if the player revealed those edges from an adjacent coordinate without stepping onto every intermediate floor coordinate named in the task.

Keep Reasoning concise (at most 2-3 sentences). Respond in exactly this format:
Reasoning: <in 2-3 sentences, what was achieved and whether it adds up to the task>
Task complete: <yes or no>
Summary: <one or two sentences describing how the playthrough went>
[STOP]"""
PLAYTHROUGH_CLARIFY_TARGET_PROMPT = """You are playing [GAME] and deciding what the player should do next.

Your task: "[TASK]"
[GUIDANCE_BLOCK]
The image is the current game screen. Here is what has been recognised on it:
[SCREEN_TILES]

You asked the player to move to "[TARGET]", but that description matches more than one thing on the screen:
[CANDIDATES]

Rewrite the description so that it matches exactly one thing on the screen: the one you meant. Include its coordinates and whatever sets it apart from the others.

Respond in exactly this format:
Reasoning: <which of the candidates you meant, and why>
Target: <the new description>
[STOP]"""

PLAYTHROUGH_MENU_OBJECTIVE_PROMPT = """You are playing [GAME] and are about to use the game's menus.

Your task: "[TASK]"
[GUIDANCE_BLOCK]
The image is the current game screen. Here is what has been recognised on it:
[SCREEN_TILES]

The player is currently [AGENT_STATE].

You decided to use the menus for this: "[INSTRUCTION]"

Write one clear, specific objective for whoever operates the menus. They see only the screen and your objective, not the task, so name only what should be selected, used, bought, read, or closed in the menu system or choice box that is currently open (or about to be opened)—including completing a shop purchase or bag item use and closing that menu back to the overworld (or, if the bag/item or party menu was opened during a battle to follow active battle instructions such as using a healing item or switching Pokemon, finishing that in-battle item use or switch on the target Pokemon so control returns to the battle rather than cancelling out without completing it). Do not bundle unrelated overworld walking or future dialogue that will happen after the menu system closes.

Then say whether this needs the main menu, the one opened with the Start button from the overworld, which holds the Pokedex, your Pokemon, the bag and the trainer card. Answer no if it is about a menu that is already open on the screen, such as a PC, a shop, a yes/no choice or a battle menu.

Respond in exactly this format:
Reasoning: <what the task needs from the menus>
Objective: <one sentence, specific>
Start menu: <yes or no>
[STOP]"""

PLAYTHROUGH_BATTLE_TIPS_BLOCK = """
Your battle tips, learned from earlier battles; follow them where they apply:
[TIPS]
"""

PLAYTHROUGH_BATTLE_INSTRUCTIONS_PROMPT = """You are playing [GAME] and a battle has just started.

Your task: "[TASK]"
[GUIDANCE_BLOCK][BATTLE_TIPS_BLOCK]
The image is the current battle screen.

Say how this battle should be fought, for whoever gives the orders in it. Keep it short: which Pokemon to use, which kind of move to favour, whether to use a Potion from the bag or switch Pokemon, whether to try to run, or whether to just win normally. Check `Active Pokemon moves at 0 PP` above if listed: never instruct the player to use a move that is at 0 PP (even if "Guidance for this task" or your battle tips recommend that move); instead, explicitly instruct them to use another damaging move that still has PP left. If an opponent resists a recommended move (showing "It's not very effective..." or "It doesn't affect...") while your active Pokemon has a neutral damaging move with PP left, instruct the player to switch to the neutral damaging move if the recommended move is not very effective rather than locking into a single resisted attack. In a trainer battle (where running is impossible), prioritize immediate damaging attacks over non-damaging accuracy or stat-lowering moves against lower-level opponents that your damaging moves can defeat directly (preferring STAB damaging moves over low-power non-STAB utility HMs like Cut when neither is resisted), but against a dangerous boss or Gym Leader Pokemon that uses an escalating multi-turn attack (such as Rollout or Fury Cutter, which doubles in power each consecutive hit) and cannot be knocked out in one hit, instruct the player to use an accuracy-lowering move (such as Smokescreen, Sand-Attack, or Flash) once or twice first so the escalating attack misses; similarly, if your active Pokemon knows a damage-reflecting move like Bide (which absorbs incoming damaging attacks and returns double the damage taken, bypassing Defense boosts and type resistance, but deals 0 damage if the opponent uses non-damaging moves) and faces a stronger or heavy-hitting boss or Gym Leader ace Pokemon (near or above your Pokemon's level that deals heavy super-effective attack damage), instruct the player to open with Bide once while at high HP (>= 50% of max HP) against that boss Pokemon rather than phrasing it as an ambiguous "Bide or <basic attack>" choice (while using direct damaging attacks against lower-level opponents, weaker opening Pokemon, or opponents that use non-damaging Defense-boosting moves like Withdraw or Harden, and to finish off a low-HP opponent); always check your active Pokemon's current/max HP on the battle screen or in `Active Pokemon last seen battle HP:` above: if your active Pokemon starts the battle at or below 50% of its max HP (or whenever its HP drops to or below 50% of max HP during the fight) and the healing bag is not known to be empty, instruct the player to open the bag and use a healing item on their active Pokemon (or switch to a healthy Pokemon) only when their active Pokemon is within 1-to-2 hits of fainting and the healing item restores substantially more HP than the opponent's attack deals per turn (when missing more than 20 HP and a stronger healing item such as MAX POTION, HYPER POTION, SUPER POTION, or FULL RESTORE is listed in `Bag items currently known:`, instruct them to use that stronger healing item once rather than repeatedly using 20-HP Potions; never instruct them to use a 20-HP Potion against an opponent whose attack deals 12 or more damage per turn when a stronger heal is available or when their Pokemon can already survive 2 or more hits, and never heal when the opponent's HP bar is already low enough to be knocked out on this turn with a damaging move). In a wild battle (even when the task or guidance asks to fight or train on wild Pokemon for EXP), always check the wild Pokemon's species and type against your active Pokemon's type and current HP: if your active Pokemon has a severe type disadvantage against the wild Pokemon (such as a Fire-type starter facing a wild Water-type or Rock/Ground-type Pokemon that can use super-effective moves) and you have no safe switch-in, or if your active Pokemon's HP is low, instruct the player to run away immediately rather than staying in and risking a blackout (and always instruct them to run during a wild battle if the wild opponent uses a super-effective move or drops your active Pokemon's HP below half when it cannot knock out the opponent on the next hit). Answer None if there is nothing special to say and the battle should simply be won.

Respond in exactly this format:
Reasoning: <what the battle screen shows and what it means for the task>
Instructions: <one short sentence, or None>
[STOP]"""
