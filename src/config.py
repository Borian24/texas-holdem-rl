from observation.schema import OBSERVATION_SIZE
import math

TRAINING_PHASE = 2
TRAINING_DECISIONS_BY_PHASE = {
    1: 10_000_000,
    2: 20_000_000,
}
TRAINING_DECISIONS = TRAINING_DECISIONS_BY_PHASE[TRAINING_PHASE]


ACTION_SPACE = 5                    # nie zmieniać
ACTION_SIZING_VERSION = 2           # wersja semantyki akcji, nie hiperparametr
STARTING_CHIPS = 200                # nie zmieniać
NUM_PLAYERS = 4                     # nie zmieniać

# FUNKCJA NAGRODY

# Dostępne warianty:
# "chip_only"       - nagroda wyłącznie za zmianę liczby żetonów
# "chip_placement"  - zmiana liczby żetonów oraz nagroda za końcowe miejsce

REWARD_MODE = "chip_placement"

# Maksymalna bezwzględna wartość nagrody za miejsce.
PLACEMENT_REWARD_WEIGHT = 3.0

if REWARD_MODE not in {"chip_only", "chip_placement"}:
    raise ValueError(f"Nieobsługiwany wariant nagrody: {REWARD_MODE}")

if not math.isfinite(PLACEMENT_REWARD_WEIGHT) or PLACEMENT_REWARD_WEIGHT < 0:
    raise ValueError("PLACEMENT_REWARD_WEIGHT musi być nieujemną, skończoną liczbą.")



TORCH_NUM_THREADS = 1               # nie zmieniać
TORCH_NUM_INTEROP_THREADS = 1       # nie zmieniać


PPO_STEPS_PER_EPOCH = 12_500
DQN_STEPS_PER_EPOCH = 10_000
IQN_STEPS_PER_EPOCH = 10_000
SAC_STEPS_PER_EPOCH = 10_000

PPO_MAX_EPOCHS = TRAINING_DECISIONS // PPO_STEPS_PER_EPOCH
DQN_MAX_EPOCHS = TRAINING_DECISIONS // DQN_STEPS_PER_EPOCH
IQN_MAX_EPOCHS = TRAINING_DECISIONS // IQN_STEPS_PER_EPOCH
SAC_MAX_EPOCHS = TRAINING_DECISIONS // SAC_STEPS_PER_EPOCH

# Faza 1 losuje osobowość każdego z trzech przeciwników niezależnie na
# początku turnieju. Brak wpisu "aggressive" jest celowy: na rozgrzewce model
# ma najpierw nauczyć się podstaw przeciwko łatwiejszemu stołowi.
PHASE1_OPPONENT_WEIGHTS = {
    "random": 0.50,
    "passive": 0.40,
    "mixed": 0.10,
}

PHASE2_OPPONENT_WEIGHTS = {
    "historical_self": 1
}
PHASE2_MAX_HISTORICAL_MODELS = 100

# Rozkład akcji osobowości Mixed jest wspólny dla treningu i ewaluacji.
# Jedno źródło zapobiega sytuacji, w której bot o tej samej nazwie zachowuje
# się inaczej podczas zbierania doświadczeń i podczas pomiaru checkpointu.
MIXED_ACTION_WEIGHTS = (0.20, 0.45, 0.18, 0.12, 0.05)
AGGRESSIVE_ACTION_WEIGHTS = (0.05, 0.15, 0.30, 0.40, 0.10)

# ZMIENNE TRENINGOWE

# Krótki test techniczny jest wykonywany przez trenera po każdej epoce. Jeden
# turniej wystarcza do wykrycia awarii połączenia model–środowisko. Wynik tego
# testu nie służy do oceny jakości; rzetelna ewaluacja używa osobnego interwału.
EVAL_SMOKE_TOURNAMENTS = 1
EVAL_SMOKE_MAX_LEARNER_DECISIONS = 5_000

# Domyślny interwał zachowujemy dla wieloagentowego PPO. DQN nadpisuje go
# interwałem liczonym w swoich decyzjach, zdefiniowanym niżej.
EVAL_INTERVAL_STEPS = 100_000
EVAL_TOURNAMENTS_PER_SUITE = 200

# Test końcowy korzysta z większej próby i innego zakresu seedów niż
# walidacja. 200 turniejów na zestaw ogranicza wariancję, ale nie wydłuża
# nadmiernie pierwszego lokalnego treningu na bezwentylatorowym MacBooku.
FINAL_EVAL_TOURNAMENTS_PER_SUITE = 200
EVAL_VALIDATION_SEED = 20_260
EVAL_FINAL_SEED = 90_260

# "independent": każdy turniej ma własny seed talii.
# "shared_seed": kolejne cztery miejsca ucznia współdzielą seed talii,
# a przedział ufności grupuje te próby.
EVAL_ROTATION_SCHEME = "independent"

if EVAL_ROTATION_SCHEME not in {"independent", "shared_seed"}:
    raise ValueError(f"Nieznany schemat rotacji ewaluacji: {EVAL_ROTATION_SCHEME!r}")

# Cztery niezależne zestawy przeciwników są liczone jednocześnie. Każdy proces
# ma własne środowisko i kopię małej sieci, więc nie współdzieli zmiennego stanu
# turnieju. Jeden wątek PyTorch na proces zapobiega nadmiernemu wykorzystaniu
# rdzeni przez cztery małe operacje inferencji.
EVAL_NUM_WORKERS = 4
EVAL_WORKER_TORCH_THREADS = 1

EVAL_DEVICE = "cpu"
EVAL_DETERMINISTIC_ALGORITHMS = True    # Dla pytorcha, TO NIE JEST deterministic_eval

# Tryb wyboru akcji podczas ewaluacji.
# PPO/SAC: "deterministic" lub "stochastic"
# DQN/IQN: "greedy"

EVAL_INFERENCE_MODES = {
    "ppo": "stochastic",
    "sac": "stochastic",
    "dqn": "greedy",
    "iqn": "greedy",
}

# Osobna rola: zamrożeni rywale w treningu fazy 2.
# IQN może również losować akcję według Q i ustawionej temperatury.
HISTORICAL_INFERENCE_MODES = {
    "ppo": "stochastic",
    "sac": "stochastic",
    "dqn": "greedy",
    "iqn": "greedy",
}
HISTORICAL_SAMPLING_TEMPERATURES = {"ppo": 1.0, "sac": 1.0, "iqn": 0.01}

# RLCard używa blindów 1/2. Jawna wartość big blinda pozwala raportować
# standardową pokerową metrykę bb/100.
BIG_BLIND = 2

# ZMIENNE TRENINGOWE DQN
DQN_LEARNING_RATE = 5e-5
DQN_GAMMA = 0.99
DQN_TARGET_NET_UPDATE = 10000 # TODO: sprawdzić czy to dobra ilość
DQN_HUBER_LOSS_DELTA = 1.0

# epsilony
DQN_EPS_MAX = 1.0
DQN_PHASE1_EPS_MIN = 0.1
DQN_PHASE1_EPS_TAU = 50_000 

# bufor
DQN_BUFFER_SIZE = 500_000
DQN_BUFFER_WARMUP = 10_000
DQN_BATCH_SIZE = 512
DQN_UPDATE_RATIO = 0.5
DQN_NUM_TRAIN_ENVS = 4
DQN_NUM_TEST_ENVS = 1

DQN_COLLECTION_STEPS = 1_000

DQN_EVAL_INTERVAL_DECISIONS = 50_000
DQN_FULL_STATE_INTERVAL_DECISIONS = 100_000

# ZMIENNE TRENINGOWE PPO
if TRAINING_PHASE == 1:
    PPO_LEARNING_RATE = 3e-4
    PPO_ENT_COEF = 0.02
else:
    # W Fazie 2 (Self-Play) zmniejszamy LR i entropię dla większej stabilności
    PPO_LEARNING_RATE = 1e-4
    PPO_ENT_COEF = 0.01

PPO_GAMMA = 0.99
PPO_GAE_LAMBDA = 0.95
PPO_VF_COEF = 0.5
PPO_EPS_CLIP = 0.2


# bufor
PPO_BUFFER_SIZE = 16384
PPO_BATCH_SIZE = 2048

# Dla macbooka
# PPO_NUM_TRAIN_ENVS = 8

# Dla Borian komputer
PPO_NUM_TRAIN_ENVS = 4
PPO_NUM_TEST_ENVS = 1


PPO_REPEAT_PER_COLLECT = 4

PPO_EVAL_INTERVAL_DECISIONS = 25_000
PPO_FULL_STATE_INTERVAL_DECISIONS = 100_000


# ZMIENNE TRENINGOWE SAC
SAC_GAMMA = 0.99
SAC_TAU = 0.005
SAC_AUTO_ALPHA = True
SAC_ALPHA = 0.05  # Wartość startowa
SAC_ALPHA_LR = 3e-4

SAC_BATCH_SIZE = 512
SAC_NUM_TRAIN_ENVS = 4
SAC_NUM_TEST_ENVS = 1

SAC_COLLECTION_STEPS = 1_000

SAC_EVAL_INTERVAL_DECISIONS = 50_000
SAC_FULL_STATE_INTERVAL_DECISIONS = 100_000

if TRAINING_PHASE == 1:
    SAC_ACTOR_LR = 1e-4
    SAC_CRITIC_LR = 1e-4
    SAC_TARGET_ENTROPY_RATIO = 0.15
    SAC_UPDATE_RATIO = 0.5
    SAC_BUFFER_SIZE = 500_000
    SAC_BUFFER_WARMUP = 10_000
else:
    SAC_ACTOR_LR = 5e-5
    SAC_CRITIC_LR = 5e-5
    SAC_TARGET_ENTROPY_RATIO = 0.25
    SAC_UPDATE_RATIO = 0.25
    SAC_BUFFER_SIZE = 1_000_000
    SAC_BUFFER_WARMUP = 10_000


# IQN
IQN_GAMMA = 0.99
IQN_TARGET_NET_UPDATE = 5000
IQN_SAMPLE_SIZE = 32
IQN_ONLINE_SAMPLE_SIZE = 16
IQN_TARGET_SAMPLE_SIZE = 16
IQN_NUM_COSINES = 64
IQN_N_STEP = 3
IQN_BATCH_SIZE = 256
IQN_NUM_TRAIN_ENVS = 4
IQN_NUM_TEST_ENVS = 1
IQN_COLLECTION_STEPS = 1_000
IQN_EVAL_INTERVAL_DECISIONS = 50_000
IQN_FULL_STATE_INTERVAL_DECISIONS = 100_000

if TRAINING_PHASE == 1:
    IQN_LEARNING_RATE = 5e-5
    IQN_BUFFER_SIZE = 500_000
    IQN_BUFFER_WARMUP = 10_000
    IQN_UPDATE_RATIO = 0.5
    
    # epsilony - Faza 1
    IQN_EPS_MAX = 1.0
    IQN_EPS_MIN = 0.1
    IQN_EPS_TAU = 500_000 
else:
    # Faza 2 (Self-Play)
    IQN_LEARNING_RATE = 1e-5
    IQN_BUFFER_SIZE = 1_000_000
    IQN_BUFFER_WARMUP = 10_000
    IQN_UPDATE_RATIO = 0.25
    
    # epsilony - Faza 2
    IQN_EPS_MAX = 0.15
    IQN_EPS_MIN = 0.05
    IQN_EPS_TAU = 1_000_000

# EWALUACJA

if TRAINING_PHASE == 1:
    EVAL_SUITES = ("random", "passive", "mixed", "phase1_mix")
else:
    EVAL_SUITES = ("phase1_mix", "baseline")


# KRYTERIUM WYBORU CHECKPOINTÓW
CHECKPOINT_SELECTION_METRIC = "macro_nps"

# Walidacja wykorzystywana do wyboru best.pth i rankingu Top-N.
VALIDATION_SUITES = ("random", "passive", "mixed")      #TODO: będziemy mieć inne boty

# Ewaluacja końcowa na osobnym panelu seedów.
FINAL_EVAL_SUITES = ("random", "passive", "mixed", "phase1_mix")    #TODO: będziemy mieć inne boty

if not VALIDATION_SUITES:
    raise ValueError("Panel walidacyjny nie może być pusty.")

if len(set(VALIDATION_SUITES)) != len(VALIDATION_SUITES):
    raise ValueError("Panel walidacyjny zawiera powtarzające się zestawy przeciwników.")

# Do rankingu dopuszczamy kompletne wyniki turniejowe.
REQUIRE_COMPLETE_VALIDATION = True

EVAL_MAX_HANDS_PER_MATCH = None
EVAL_MAX_ACTIONS_PER_MATCH = 5_000

