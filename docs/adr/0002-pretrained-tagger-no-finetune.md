# 用現成角色 tagger，不拿糧倉圖 fine-tune

使用者只要模型認角色並搬進已有單人／CP 夾，且不要把糧倉上傳去訓練。我們改跑公開的 Danbooru 角色模型（WD Tagger / animetimm，本機 ONNX），再用對照表把 tag 對到單人夾名，最後走既有路由器。糧倉圖只在可選的「抽樣建對照表」時讀幾張，不更新模型權重。

**Status**: accepted

**Supersedes**: ADR-0001 裡「整網 fine-tune + Colab 上傳」這條路；兩段自訓 ONNX 仍留在程式裡，但不再是預設流程。
