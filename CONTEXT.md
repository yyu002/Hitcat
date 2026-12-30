# Hitcat

把未整理的動漫同人圖，依角色外觀歸到已存在的作品／單人／已知 CP 資料夾。

## Language

**作品**:
一款遊戲世界，目前是 HSR、原神、ZZZ，以及 other。
_Avoid_: GSH, game, 遊戲系列, category

**角色**:
一個可辨識的人物。標籤來自單人資料夾名稱，不是 CP 資料夾名稱。
_Avoid_: tag, class, 人物資料夾

**出演**:
一張圖通過門檻後認定出現的角色集合。
_Avoid_: prediction, labels, 角色列表

**單人**:
只裝一位角色的既有資料夾，也是該角色的歸檔目標。在糧倉裡通常位於單人總夾底下的分區內，例如 `solo/regionC/charE`。
_Avoid_: solo class, 角色 class, solo（那是總夾，不是一位角色）

**CP**:
一組已知角色組合，且資料夾已經存在。不是任意兩人臨時開夾。
_Avoid_: pairing, ship, 自動組合

**待確認**:
無法安全歸檔的暫存：作品是 other、作品信心不足、出演對不上任何單人或完全符合的 CP。
_Avoid_: 不知道, other 資料夾（當作品已確定時）, review bin

**糧倉**:
已經用資料夾分好角色／CP 的圖庫；單人夾與 CP 夾是歸檔目標。
_Avoid_: dataset root, library（對使用者）

**對照表**:
現成模型輸出的角色 tag 對到糧倉裡的單人夾名。
_Avoid_: 訓練標籤, label map（對使用者）
