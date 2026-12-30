"""領域常數：作品名稱、副檔名、可疑糧倉資料夾。"""

from __future__ import annotations

# 作品 id，也是目的地主資料夾名
SERIES_IDS = ("HSR", "原神", "ZZZ", "other")
KNOWN_SERIES = ("HSR", "原神", "ZZZ")

REVIEW_FOLDER = "待確認"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif")

# 資料夾全名（不分大小寫）視為不可當角色標籤
SUSPECT_FOLDER_NAMES = {
    "其他",
    "待確認",
    "待定",
    "雜",
    "杂",
    "未分類",
    "未分类",
    "未整理",
    "暫存",
    "暂存",
    "不知道",
    "other",
    "others",
    "unknown",
    "review",
    "misc",
    "etc",
}

# 檔名／路徑規則：只輔助作品，不輔助角色
SERIES_PATH_PATTERNS = {
    "HSR": r"(hsr|starrail|star rail|honkai|崩壞星穹|崩坏星穹|星穹鐵道|星穹铁道|崩壊スターレイル|スターレイル|スタレ|崩スタ)",
    "原神": r"(gsh|genshin|原神|げんしん)",
    "ZZZ": r"(zzz|zenless|絕區零|绝区零|zone zero|ゼンレス|ゼンゼロ)",
}

# 糧倉裡放角色單人夾的總夾名稱（不分大小寫；＆ 與 & 視為相同）
from hitcat.folder_names import FOLDER_NAMES

SOLO_CONTAINER_NAMES = {str(n) for n in FOLDER_NAMES["solo_container_names"]}
SOLO_CONTAINER_PREFIX = FOLDER_NAMES.get("solo_container_prefix")

# 單人總夾底下不當成角色的分區／雜項
SOLO_JUNK_NAME_MARKERS = tuple(str(n) for n in FOLDER_NAMES["solo_junk_name_markers"])

# CP 資料夾名裡常見的分隔
CP_SEPARATORS = ("+", "＋", "&", "＆", "×", "✕", "/", "／", "·", "・", "_", "-", "和", "与", "＆")

DEFAULT_IMAGE_SIZE = 448
DEFAULT_GAME_CONFIDENCE_MIN = 0.55
DEFAULT_CHARACTER_THRESHOLD = 0.45
DEFAULT_BACKBONE = "hf-hub:animetimm/swinv2_base_window8_256.dbv4-full"

# 現成 WD Tagger（imgutils 模型名；v3 認得較新的角色，例如charA）；第一次執行會從 HuggingFace 下載，不拿糧倉訓練
DEFAULT_WD_TAGGER = "SwinV2_v3"
DEFAULT_TAG_MAP_PER_FOLDER = 5

# 選用的較新 tagger（t182u）：PixAI Tagger v0.9（Danbooru 2025-01 資料、Apache-2.0、約 1.27 GB）。
# 只是選項，預設仍是 DEFAULT_WD_TAGGER；用 --model pixai-v0.9 開。每個模型有自己的 tag_map（tag_map.<模型>.json）。
PIXAI_MODELS = {"pixai-v0.9": "v0.9"}
PIXAI_GENERAL_THRESHOLD = 0.35

# 一般 tag 裡 chibi 分數超過這個值，就把單人圖當 Q 版
DEFAULT_CHIBI_THRESHOLD = 0.5

# 比長相（CCIP）：tagger 認不出人時才用；差距 <= 這個值才歸檔（第一關自我測驗挑的嚴格值）
DEFAULT_CCIP_ACCEPT = 0.08
# 每個角色從單人夾固定抽幾張當參考
DEFAULT_CCIP_REFS = 10

# 人數 tag（1girl、2boys、multiple_girls…）分數 >= 這個值才採信。
# 0.6 是看第一批定的：char_ah那張單人圖有 2girls 0.57，0.5 會誤擋；charB雙人圖 2girls 0.98 照樣擋得到。
DEFAULT_PERSON_COUNT_THRESHOLD = 0.6
# no_humans 分數 >= 這個值，但 tagger 又認出角色：畫面人數判斷不了，不放單人夾
DEFAULT_NO_HUMANS_THRESHOLD = 0.5

# 搭檔比長相：候選搭檔必須比主角本人更像至少這個差距，避免單人圖把主角自己誤判成搭檔
DEFAULT_PARTNER_MARGIN = 0.02

# 檔名列多位但看圖只有 1 人時，在檔名候選名單內比長相的單人門檻與領先幅度
DEFAULT_FILENAME_CCIP_ACCEPT = 0.14
DEFAULT_FILENAME_CCIP_MARGIN = 0.05

# 同作者成對單人圖推論 CP：單張在檔名候選內比長相的寬鬆記錄門檻（只供成對配對用，不單獨歸單人夾）
DEFAULT_PAIR_CCIP_ACCEPT = 0.20
DEFAULT_PAIR_CCIP_MARGIN = 0.08

# 混合作品跨作品驗證：無檔名線索時，用跨作品比長相擋下 tagger 誤認成別款遊戲
DEFAULT_CROSS_GAME_MAX_SCORE = 0.15
DEFAULT_CROSS_GAME_LOW_TAGGER = 0.65
DEFAULT_CROSS_GAME_BAD_CCIP = 0.18
DEFAULT_CROSS_GAME_CCIP_MARGIN = 0.01
