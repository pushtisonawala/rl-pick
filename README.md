# rl-pick

A simulated robot arm that learns to pick objects with reinforcement learning,
then finds its own failures and retrains on them. Built for Rs 0.

> Work in progress. Week 1 done: simulator, randomised scenes with fixed test
> sets, a CPU (Gymnasium) and a GPU (MJX) environment that agree on 100
> identical scenes, and a first PPO agent that lifts a cube.

## Setup

Requires Python 3.10-3.12 and Git.

```bash
git clone https://github.com/<your-username>/rl-pick.git
cd rl-pick
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Robot models (Franka Panda from MuJoCo Menagerie), downloaded once
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git envs/assets/mujoco_menagerie
cd envs/assets/mujoco_menagerie
git sparse-checkout set franka_emika_panda
cd ../../..
```

## Day 1 scripts

Run from the repo root.

| Script | What it does |
| --- | --- |
| `python day1/01_check_install.py` | Prints versions, loads the Panda, steps the physics |
| `python day1/02_view_panda.py` | Interactive 3D viewer (macOS: `mjpython day1/02_view_panda.py`) |
| `python day1/03_scripted_joints.py` | Moves through joint poses, opens/closes the gripper, saves `videos/day1_joints.mp4` |
| `python day1/04_move_to_point.py` | Steers the gripper to x, y, z points with inverse kinematics, saves `videos/day1_move_to_point.mp4` |

## Day 2 scripts

| Script | What it does |
| --- | --- |
| `python day2/01_view_scene.py [seed] [n_cubes]` | Interactive viewer of a random scene (macOS: `mjpython`) |
| `python day2/02_random_scenes.py` | 8 random layouts (1 and 4 cubes), checks for overlaps, saves `videos/day2_random_scenes.png` |
| `python day2/03_scripted_pick.py [n]` | Hand-written pick on `n` random layouts (default 20), prints success rate, saves `videos/day2_scripted_pick.mp4` |
| `pytest tests/` | Checks the sampler (no overlaps, inside the bin, repeatable) and that the scripted pick works |

`envs/scene.py` builds the scene on top of the Panda: a table (top at z = 0),
a bin, a drop zone and cubes. `SceneParams` holds every size and position;
`sample_object_poses` places objects with rejection sampling so none overlap;
`PickScene.reset(seed)` gives a new random layout. The Menagerie gripper only
squeezes with about 2 N, so the scene makes it 10x stronger
(`gripper_strength`); without that the cube slips out on lift.

`envs/scripted_pick.py` is the hand-written pick: above, descend, close, lift,
carry, lower, release, retreat. The gripper turns to line up with the cube,
and targets slide in straight lines so the fingers never touch the bin walls.

## Day 3: Gymnasium environment

`envs/pick_env_cpu.py` (`PickEnvCPU`) wraps the scene in the standard
Gymnasium API (`reset`, `step`). The agent moves the gripper, not the joints:
`action = [dx, dy, dz, grip]` in [-1, 1], up to 2 cm per step, 20 steps per
second; the Day 1 IK controller turns it into joint targets. Observation: 23
numbers (gripper position and speed, finger gap, cube position, rotation and
speed, gripper-to-cube and cube-to-drop-zone vectors). Tasks: `lift` (hold the
cube 10 cm up) and `place` (cube resting in the drop zone). The reward is a sum
of terms (reach, grasp, lift, place, success, action, bin_contact, failure),
each returned separately in `info["reward_terms"]`. The episode ends early if
the cube leaves the bin and is lost.

`envs/heuristic_policy.py` is a hand-written policy that only uses the
observation; it solves fixed lift and place 10/10, proving the task is
solvable through this interface.

| Script | What it does |
| --- | --- |
| `python day3/01_check_env.py [lift\|place]` | Gymnasium env checker, observation and action spaces, reward terms for random vs. hand-written play |
| `python day3/02_heuristic_video.py [lift\|place]` | Films the hand-written policy, saves `videos/day3_heuristic_<task>.mp4` |
| `pytest tests/` | env checker, reset, success and out-of-bin detection (part of the full suite) |

## Day 4: CPU PPO baseline

| Script | What it does |
| --- | --- |
| `python train/train_ppo_cpu.py` | Trains SB3 PPO with `train/configs/day4_lift_fixed.json` (one cube, fixed position, lift). Saves to `runs/day4_lift_fixed/` |
| `tensorboard --logdir runs` | Live training graphs, incl. every reward term (`reward_terms/*`) and `episode/grasp_rate` |
| `python train/evaluate.py --run runs/day4_lift_fixed` | Success rate of the trained agent vs. the hand-written policy |
| `python train/record_rollout.py --run runs/day4_lift_fixed` | Saves `videos/day4_first_rollout.gif` |
| `python train/plot_training.py --run runs/day4_lift_fixed` | Saves the learning curves as `runs/day4_lift_fixed/learning_curves.png` |

First result (600k steps, 2 envs, 21 min on 2 CPU cores): reaching learned by
~50k steps, grasping by ~80k, lifting by ~180k, 100% success from ~450k;
30/30 on evaluation. Known limit: the gripper always points straight down, so
cubes at random angles need a wrist-turn action before randomized training.

`envs/panda_utils.py` holds the shared pieces: model loading (with a `tcp`
site between the fingertips and gravity compensation), and a damped
least-squares IK step with a posture term that keeps the arm away from the
joint 1 / joint 3 singularity.

## Day 5: randomisation and fixed test sets

Every number in `SceneParams` can now be a range, drawn fresh for every
episode: object shapes (boxes in many proportions, spheres), sizes, masses,
frictions, positions and turns, 1-5 objects with one red target, arm joint
damping, sensor noise on observed positions, action noise and action delay.
The defaults are still the Day 2-4 scene; `envs/day5_params.py` holds the
training ranges. `sample_scene()` returns a `SceneSpec` (one exact scene) that
saves to JSON and replays exactly via `env.reset(options={"scene": spec})`.

The model has 5 fixed object *slots*; each scene writes its sizes, masses,
frictions and inverse weights straight into the model arrays instead of
rebuilding the model (what the GPU version needs). The environment gains a
wrist-turn action (`yaw_action=True`) and an extended 46-number observation
(target size and shape, wrist turn, other objects relative to the target).

Fixed test sets (`evals/test_sets/*.json`, 400 scenes) come from their own
seed, are never read by training, and are fingerprinted in `manifest.json`:

| Set | Scenes | What it measures |
| --- | --- | --- |
| `single_cube` | 50 | the Day 4 cube anywhere in the bin |
| `single_object` | 100 | one random object, with noise and delay |
| `multi_object` | 100 | 2-5 objects, pick the red target |
| `hard` | 100 | worst end of every range |
| `out_of_distribution` | 50 | just beyond the training ranges |

| Script | What it does |
| --- | --- |
| `python day5/01_random_scenes.py` | 8 random scenes, printed and saved as `videos/day5_random_scenes.png` |
| `python evals/make_test_sets.py` | builds the test sets (refuses to overwrite them) |
| `python evals/run_test_sets.py --policy heuristic` | scores a policy on every set (`--run runs/X` for SB3, `--brax-ckpt` for Brax) |

First scores (lift): hand-written policy 100 / 74 / 80 / 33 / 56 % on the five
sets; the Day 4 agent 0 % on `single_cube`: it memorised its one position.

## Day 6: GPU version (MJX) and Brax PPO

`envs/pick_env_mjx.py` is the same task in JAX for MuJoCo Playground's classic
`MjxEnv` interface (`playground==0.2.0`; newer releases moved to PyTorch):
same model, controller (IK rewritten in JAX), observation, reward terms and
success checks. Scenes come from a bank made by the CPU sampler and settled on
the CPU (`envs/scene_bank.py`), so both versions start every scene identically.

| Script | What it does |
| --- | --- |
| `python day6/01_parity_test.py` | 100 identical scenes, CPU vs MJX: first observation, rewards, success flags |
| `python train/train_brax_mjx.py --ckpt-dir DIR` | Brax PPO on the GPU, checkpoints + `progress.json` in DIR (`--smoke` for a tiny CPU check) |
| `notebooks/day6_brax_ppo_colab.ipynb` | the Colab run, saving to Google Drive |

GPU extras: `pip install -r requirements-gpu.txt` (versions pinned to the
tested combination; the training script carries a one-line shim because Brax
0.14.2 still calls a function JAX 0.12 removed).

Parity result (100 scenes, lift, noise off, simple gripper collisions):
first observations identical (max difference 1.2e-7), rewards over the first
40 steps equal to 1.6e-5, success flag agrees in 96 % of scenes, episode
reward within 0.5 % (median). MJX succeeds slightly less often (85 % vs 89 %)
because it replays the CPU's actions open-loop and cannot correct small
contact differences after a grasp. Also passed on Colab's T4 GPU (10 scenes).

The `--smoke` run compiled, trained 800 steps and saved a checkpoint on a
2-core, 8 GB CPU machine (it then ran out of memory compiling the final
evaluation; Colab has more). `evals/run_test_sets.py --brax-ckpt` loads Brax
checkpoints with `train/brax_policy.py` (Brax's own loader crashes on empty
settings) and plays the CPU test sets with them.

`pytest tests/` runs 44 checks; `RUN_SLOW=1 pytest tests/` adds the MJX ones.

## Design choices so far

**Why end-effector (gripper) actions, not joint actions.** The agent outputs
"move the gripper up to 2 cm this way, open or close, turn the wrist", and the
damped-least-squares IK from Day 1 turns that into 7 joint targets. A joint
action space would make the agent learn the arm's kinematics before it could
learn anything about picking. Gripper actions are close to the task, make
random exploration move the hand in sensible straight-ish lines, transfer to
other arms with an IK, and match how real pick systems are commanded. The
cost: the agent cannot exploit the 7th joint or move faster than the IK and
motors allow (about 0.8 cm per step in practice).

**Why a staged reward.** The reward is a sum of terms that switch on in
order: reach (gripper near target), grasp (both fingers touching), lift (held
and raised, capped at 10 cm), place (carried toward the zone, place task
only), success. A sparse "1 on success" reward almost never fires for a random
arm, so there is nothing to learn from; the stages give a trail to follow, and
each stage is only paid once the previous one holds (lift only while
grasped), which stops the agent farming an early stage. The Day 4 curves show
the stages being learned in order (reach ~50k steps, grasp ~80k, lift ~180k).
Every term is logged separately, so a stuck stage is visible at once.

**Why success does not end the episode.** Success pays every step while it
holds. Ending the episode on success would cut off future reward, which can
teach an agent to avoid succeeding; this way it learns to succeed fast and
hold. Only losing the target ends an episode early, with a penalty.

**Why small penalties.** Action size, bin contact and losing the object are
penalised lightly so they shape behaviour without drowning the stage rewards.

**Why a hand-written policy beside every task.** It sees only the observation
and acts through the same interface. If it can solve a setting, the setting
is solvable, so an RL failure is a learning problem, not an environment bug.
It is also the baseline every agent is compared against.

**Why scripted and analytic checks before RL.** The Day 2 scripted pick found
that the Menagerie gripper squeezes with ~2 N and drops the cube on lift;
`gripper_strength = 10` (~20 N, closer to the real Panda) fixed it. Finding
that with an RL agent would have looked like "PPO doesn't learn".

**Why randomise per episode, and why everything.** The Day 4 agent scores
0 % when its cube is simply moved: it memorised one motion. Randomising
positions, shapes, sizes, masses, frictions, damping, noise and delay forces a
policy that reads the observation, and covers the gap to a real robot
(domain randomisation). Defaults stay non-random so earlier days still work.

**Why fixed object slots instead of rebuilding the model.** The GPU version
cannot build a new model inside a training run. Each slot has a box and a
sphere; the unused one shrinks to 1 mm inside the other. Sizes, masses and
everything MuJoCo derives from them (bounding boxes, inverse weights, mass
matrix diagonal) are written by formula; a test checks them against
`mj_setConst`. Forgetting the inverse weights made the physics blow up.

**Why boxes and spheres, not cylinders.** MJX cannot collide cylinders with
boxes or meshes, so a cylinder would fall through the bin on the GPU.

**Why the gripper collides as boxes in the randomised setting.** The first
Colab run made about one evaluation per hour: each scene had ~1,000 possible
contacts, mostly the hand's and fingers' detailed shapes against 5 object
slots. Now the hand collides as its bounding box and each finger as a box
trimmed level with its pad, plus the two main pads (`simple_gripper_collisions`).
Measured: about 4x faster in MJX, and the hand-written policy grips better than
with the detailed shapes (74 vs 62 % on `single_object`). A first try with
untrimmed finger boxes was as fast but gripped worse (39 %): they stuck out
3 mm past the pads.

**Why arm-link collisions are off.** The links never reach the table or bin in
this task, and their detailed meshes made MJX many times slower. Hand and
fingers still collide with everything.

**Why fixed, fingerprinted test sets.** Scores are comparable across days
only on identical scenes. The sets use their own seed, training never reads
them, and a changed file is refused.

**Why a scene bank for the GPU.** The GPU version picks scenes made by the
CPU sampler and settled by CPU physics, so the scene distribution is
identical and both versions start every scene bit-for-bit the same, which is
what makes the parity test meaningful.

## Project layout

```
envs/          environments and robot helpers (assets/ holds Menagerie)
day1/ ... day6/  learning scripts, one folder per day
train/         training scripts and configs (week 1-2)
curriculum/    failure mining and scene generation (week 2-3)
evals/         fixed test sets and evaluation (week 1-3)
notebooks/     Kaggle and Colab training notebooks
demo/          static demo page for GitHub Pages
tests/         pytest
videos/        rendered rollouts (not committed)
```

## Roadmap

- [x] Day 1: simulator, viewer, scripted and IK control
- [x] Day 2: bin scene, randomized scenes, scripted pick
- [x] Day 3: Gymnasium environment and reward
- [x] Day 4: first PPO baseline
- [x] Day 5: randomisation, 1-5 objects with a target, fixed test sets
- [x] Day 6: MJX port, CPU/MJX parity test, Brax PPO on Colab
- [x] Day 7: design notes (below)
- [ ] Week 2-3: GPU training, failure mining, auto-curriculum, evals
