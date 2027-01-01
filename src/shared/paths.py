"""
All the file paths of the project, in ONE place.
Both team members import from here, so nobody types paths by hand.
"""
from pathlib import Path

# Root of the repository (2 folders above this file: src/shared/ -> repo)
ROOT = Path(__file__).resolve().parents[2]

# --- Data ---
RAW_DATA = ROOT / "data" / "raw" / "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"

GROUND_TRUTH_DIR = ROOT / "data" / "ground_truth"       # real answers - keep private
TRAIN_SET = GROUND_TRUTH_DIR / "Train_Set_70pct.csv"
TEST_SET = GROUND_TRUTH_DIR / "Test_Set_30pct_With_Outcomes.csv"

TEST_PROFILES_DIR = ROOT / "data" / "test_profiles"     # what the AI is allowed to see
TEST_PROFILES = TEST_PROFILES_DIR / "Customer_Profiles_Test_Set_No_Outcomes.csv"

# --- Outputs ---
PREDICTIONS_DIR = ROOT / "outputs" / "predictions"
EVALUATION_DIR = ROOT / "outputs" / "evaluation"
XAI_DIR = ROOT / "outputs" / "xai"
TRACES_DIR = ROOT / "outputs" / "traces"
AUDIT_DIR = ROOT / "outputs" / "audit"

# --- Configs & Schemas ---
CONFIGS_DIR = ROOT / "configs"
SCHEMAS_DIR = ROOT / "schemas"
