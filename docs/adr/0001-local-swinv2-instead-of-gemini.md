# 用本機 SwinV2 兩段模型取代 Gemini

ver1 用 Gemini 免費多模態模型對同人圖做作品分類，錯得太多且無法針對我們的角色／CP 資料夾微調。我們改從 Danbooru 預訓練的 SwinV2（`animetimm/swinv2_base_window8_256.dbv4-full`）換頭後整網 fine-tune：先做作品 softmax，再做該作角色多標籤，最後用既有資料夾清單路由到單人、完全符合的 CP，或待確認。

本機是 AMD GPU，Windows 上幾乎不能用 CUDA／ROCm 訓練，所以訓練放 Colab／Kaggle，本機只跑 ONNX（DirectML 或 CPU）。不把每個資料夾當一個 softmax class，因為 CP 是角色組合，類別會膨脹且無法表達「這張有 A 和 B」。

**Status**: accepted

## Considered Options

- 繼續 Gemini：無法穩定認角色，也改不了權重。
- 現成 tagger + 對照表、不 fine-tune：上手快，但對齊的是 Danbooru 英文 tag，不是糧倉資料夾。
- 本機 DirectML／CPU 訓練：可做但極慢，且 SwinV2 448 容易卡死。
- ImageNet ViT 從頭 fine-tune：沒有動漫先驗，同樣資料量通常比較差。
