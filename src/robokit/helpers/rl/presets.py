"""PPO presets, one per task: `ppo.PPO(env, presets.lift)`."""

from robokit.helpers.rl.ppo import PPOConfig


# --- classic control ---------------------------------------------------------
classic_control = PPOConfig(hidden=(64, 64), horizon=32)
cartpole = PPOConfig(hidden=(64, 64), horizon=32, normalize=False)

# --- gripper -----------------------------------------------------------------
lift = PPOConfig(entropy=0.005)
panda_pick = PPOConfig(gamma=0.97, entropy=0.02)
panda_cabinet = panda_pick
cube_manipulation = panda_pick
aloha_handover = PPOConfig(gamma=0.97, hidden=(256, 256, 256))
# discount, policy widths, unroll length and a state-dependent, tanh-squashed std
aloha_peg = PPOConfig(gamma=0.97, hidden=(256, 256, 256, 256), horizon=40, std="state")
nist_assembly = PPOConfig(  # AssembleNIST's
    gamma=0.995,
    value_coef=1.0,
    entropy=0.005,
    lr=1e-4,
    lr_range=(1e-5, 1e-3),
    kl=0.08,  # 8x AssembleNIST's target: the rate stays at its cap
    epochs=5,
    minibatches=4,
    grad_clip="joint",
    reshuffle=True,
    horizon=32,
    std_range=(1e-3, 2.0),
)

# --- locomotion --------------------------------------------------------------
h1_gait = PPOConfig(gamma=0.97)
# tanh-squashed actions, their entropy keeping the means off saturation
go1_getup = PPOConfig(
    std="state",
    squash_entropy=True,
    gamma=0.97,
    entropy=0.01,
    lr=3e-4,
    lr_range=(3e-4, 3e-4),
    horizon=20,
    minibatches=32,
    epochs=4,
)
go1_handstand = PPOConfig(entropy=0.001, lr=3e-4, lr_range=(3e-4, 3e-4))  # a fixed rate
g1_tracking = lift

# --- dex ---------------------------------------------------------------------
rotate = PPOConfig(  # a wide start (init_std, before tanh) makes the seeds' gaits hold in Isaac Sim more often
    value_coef=4.0,
    entropy=0.003,
    kl=0.02,
    reshuffle=True,
    grad_clip="joint",
    horizon=8,
    init_std=1.5,
    normalize_rollout=True,
)
reorient = PPOConfig(horizon=40, epochs=4, minibatches=32)  # gamma, entropy, MLPs: the defaults
pen_spin = PPOConfig(entropy=0.003, lr=3e-4, horizon=32, init_std=0.5)

__all__ = [
    "aloha_handover",
    "aloha_peg",
    "cartpole",
    "classic_control",
    "cube_manipulation",
    "g1_tracking",
    "go1_getup",
    "go1_handstand",
    "h1_gait",
    "lift",
    "nist_assembly",
    "panda_cabinet",
    "panda_pick",
    "pen_spin",
    "reorient",
    "rotate",
]
