/**
 * Bilingual EN / 日本語 dictionary for the MDS_WSI Interactive Method Overview.
 * Restrained academic terminology; no promotional buzzwords.
 */

export const MESSAGES = {
  en: {
    brandSub: "Paper Companion · Leukemia Research 157, 107923 (2025)",
    navPipeline: "Pipeline",
    navDemo: "Synthetic Model",
    navRefs: "References",

    heroTitle: "MDS_WSI: Interactive Method Overview",
    heroLead:
      "Companion web visualization for deep learning-based morphological assessment of cytogenetically defined myelodysplastic syndrome (cMDS) on bone marrow smears. Inspect the disentangled 3-channel mask pipeline and test an in-browser logistic classifier on 100% synthetic morphological features.",
    badgeSynthetic: "Illustrative synthetic model — not patient data",
    badgePaper: "Kaji et al., Leukemia Research (2025)",
    badgeZeroBuild: "Client-side ES2022 · Float64Array",

    s1Kicker: "Stage 1 · Pipeline Overview",
    s1Title: "Disentangled WSI Assessment Pipeline",
    s1Desc:
      "Following src/mds_wsi/, each patient's 40× bone marrow smear is represented by five cropped fields. A U-Net segments every field into three binary mask channels—nucleated cells (R), nuclei (G), and red blood cells (B)—so EfficientNet-B0 classifiers can isolate color/texture from contour and spatial distribution.",

    maskCardTitle: "3-Channel Mask Disentanglement (Synthetic Field)",
    maskCardSub:
      "Select any of the six Table 1 model presets to inspect the active channel(s) and clinical anemia flag.",
    legendRbc: "RBC (B ch)",
    legendNc: "Nucleated cell (R ch)",
    legendNuc: "Nucleus (G ch)",
    legendFat: "Fat droplet",
    panelRgbField: "Synthetic RGB field (WSIx40)",
    panelRgbInput: "RGB color input",
    panelRbcMask: "RBC mask (B ch)",
    panelNcMask: "NC + nuclei mask (R+G)",
    toggleCmdsField: "Synthetic cMDS (rouleaux)",
    toggleNormalField: "Synthetic Normal",
    presetAnemiaYes: "Anemia covariate: ON (Hb < 10 g/dL appended before FC head)",
    presetAnemiaNo: "Anemia covariate: OFF (image features only)",
    presetDesc: {
      AI_RGB:
        "Full 3-channel color field (WSIx40): retains staining color, cytoplasmic texture, and cell contours.",
      "AI_RGB+anemia":
        "Full 3-channel color field fused with the binary clinical anemia flag immediately prior to the FC heads.",
      AI_RBC:
        "B-channel binary mask only (WSIx40_mask): isolates erythrocyte contours and spatial/rouleaux distribution without staining color.",
      "AI_RBC+anemia":
        "B-channel RBC binary mask fused with the binary anemia flag. Highest diagnostic accuracy and AUC reported in Kaji et al. (2025).",
      AI_NC:
        "R+G-channel binary mask (WSIx40_mask): retains nucleated cell cytoplasm and nuclear contours while masking out RBCs.",
      "AI_NC+anemia":
        "R+G-channel nucleated cell + nucleus mask fused with the binary clinical anemia flag.",
    },

    aggCardTitle: "Hierarchical Patient Voting (5 Cropped Fields)",
    aggCardSub:
      "Illustrative synthetic patch scores showing how per-field averaging followed by a 5-field median (train.py) resists one artifact-affected field.",
    aggMedianLabel: "5-field median",
    aggMeanLabel: "Naive field mean",
    aggOutlierBtn: "Shift outlier field",
    aggLegendNormal: "Representative field mean",
    aggLegendOutlier: "Artifact / outlier field",

    s2Kicker: "Stage 2 · Synthetic Feature Model",
    s2Title: "Morphological Feature Space & Logistic Decision Boundary",
    s2Desc:
      "Adjust synthetic class separation, relative feature weights, sample count, noise, and decision threshold. Exact L2-regularized logistic regression is fitted on a synthetic training cohort (N) via Newton-Raphson (IRLS) with Armijo line search using Float64Array buffers, and evaluated on an independent held-out synthetic test cohort (N). All points and metrics below are illustrative synthetic data.",

    ctrlTitle: "Synthetic Cohort & Model Parameters",
    ctrlSub: "Refits on train cohort and evaluates on held-out synthetic test cohort.",
    lblSeparation: "Class separation (Δ)",
    lblWRbc: "Relative RBC weight (w₁)",
    lblWNuc: "Relative nuclear weight (w₂)",
    lblSamples: "Synthetic patients per split (N)",
    lblNoise: "Feature noise (σ)",
    lblThreshold: "Classification threshold (τ)",
    lblUseAnemia: "Include anemia flag (+anemia covariate)",
    btnResample: "Resample seed",
    btnReset: "Reset defaults",
    eqCaption: "Newton-Raphson (IRLS) logistic model (penalty λ/(2N)·‖θ₁:‖², λ = 0.05):",

    scatterTitle: "2D Held-Out Synthetic Test Space & Boundary",
    scatterSub:
      "Shading indicates predicted side of τ and distance from it (evaluated at anemia = 0.5 when the covariate is active). Solid/dashed lines mark p = τ for anemia = 1/0.",
    axisX: "Synthetic RBC cluster / rouleaux index (x₁)",
    axisY: "Synthetic nuclear / contour index (x₂)",
    legNormalNoAnemia: "Normal (w/o anemia)",
    legNormalAnemia: "Normal (w/ anemia)",
    legCmdsNoAnemia: "cMDS (w/o anemia)",
    legCmdsAnemia: "cMDS (w/ anemia)",
    legBoundary: "p = τ boundary",
    legBoundaryAnemia: "p = τ (anemia = 1)",
    legBoundaryNoAnemia: "p = τ (anemia = 0)",

    rocTitle: "Held-Out Test ROC Curve & Operating Point",
    rocSub:
      "Exact tie-aware empirical ROC curve on the held-out synthetic test cohort with threshold τ highlighted. When +anemia is active, the morphology-only curve is overlaid; DeLong p-value is illustrative.",
    delongPrefix: "Illustrative DeLong (+anemia vs morphology only, held-out test)",
    ariaMask: "Synthetic bone marrow RGB field alongside the selected model input mask channel",
    ariaAgg: "Synthetic five-field patch score plot comparing median and naive mean aggregation",
    ariaScatter: "Two-dimensional held-out synthetic morphological feature scatter plot with logistic decision boundary",
    ariaRoc: "Empirical ROC curve on held-out synthetic test cohort with current threshold operating point",
    rocAxisX: "False Positive Rate (1 − Specificity)",
    rocAxisY: "True Positive Rate (Sensitivity)",
    rocFullLabel: "Current model",
    rocBaseLabel: "Morphology only",

    mAuc: "ROC AUC",
    mAcc: "Accuracy",
    mSens: "Sensitivity",
    mSpec: "Specificity",
    mF1: "F1 Score",
    mLoss: "Log-Loss",

    cmTitle: "Confusion Matrix (at threshold τ)",
    cmActualNeg: "Actual Normal (0)",
    cmActualPos: "Actual cMDS (1)",
    cmPredNeg: "Pred Normal",
    cmPredPos: "Pred cMDS",

    stratTitle: "Anemia-Stratified Metrics (Table 3 Format)",
    stratSubgroup: "Subgroup",
    stratAll: "All patients",
    stratWithAnemia: "w/ anemia",
    stratWithoutAnemia: "w/o anemia",
    stratN: "n",
    stratPrec: "Precision",
    stratRec: "Recall",
    stratF1: "F1",
    stratAcc: "Accuracy",

    s3Kicker: "Stage 3 · Citation & Companion Resources",
    s3Title: "Published Paper, Sibling Repository & CLI Quickstart",
    s3Desc:
      "Source code, synthetic cohort generator, PyTorch training pipeline, DeLong test, and Grad-CAM++ attribution are available in the GitHub repository. No clinical WSI images or patient-level records are distributed.",

    citeTitle: "Citation (CITATION.cff)",
    btnCopyBib: "Copy BibTeX",
    copied: "Copied.",
    copyFailed: "Select and copy manually.",
    linksTitle: "Related Repositories & Web Demos",
    linkSiblingDemo: "MyelodysplasticSyndrome — Web Demo",
    linkSiblingRepo: "MyelodysplasticSyndrome — GitHub",
    linkThisRepo: "MDS_WSI — GitHub Repository",
    linkDoi: "Leukemia Research 157, 107923 (DOI)",
    cliTitle: "Python CLI Quickstart (Synthetic Cohort)",
    dataNoteTitle: "Data Availability & Open-Data Policy",
    dataNoteBody:
      "This web page runs strictly on synthetic illustrative data generated locally in your browser. As stated in the published paper, the clinical bone marrow smear dataset is available from the corresponding author upon reasonable request.",

    footerLeft: "MDS_WSI · MIT License · Shizuo Kaji & collaborators",
    footerRight:
      "Interface and modernization assisted by Google Gemini and Claude.",
  },
  ja: {
    brandSub: "論文コンパニオン · Leukemia Research 157, 107923 (2025)",
    navPipeline: "パイプライン",
    navDemo: "合成モデル",
    navRefs: "文献・リンク",

    heroTitle: "MDS_WSI：手法概要とインタラクティブデモ",
    heroLead:
      "骨髄塗抹標本上の細胞遺伝学的骨髄異形成症候群（cMDS）を対象とした深層学習ベース形態評価の解説ページです。3チャネルマスク分離パイプラインの構成と、100%合成の形態特徴に対するブラウザ内ロジスティック回帰モデルを確認できます。",
    badgeSynthetic: "説明用の合成モデル（患者データではありません）",
    badgePaper: "Kaji et al., Leukemia Research (2025)",
    badgeZeroBuild: "クライアント完結 ES2022 · Float64Array",

    s1Kicker: "Stage 1 · パイプライン概要",
    s1Title: "マスク分離による WSI 形態評価パイプライン",
    s1Desc:
      "src/mds_wsi/ の実装に沿って、各症例の40倍視野から5枚のクロップ画像を使用します。U-Net により有核細胞（R）・核（G）・赤血球（B）の3チャネル二値マスクへ分離し、EfficientNet-B0 で色・質感と輪郭・空間配置の寄与を切り分けます。",

    maskCardTitle: "3チャネルマスク分離（合成視野）",
    maskCardSub:
      "論文 Table 1 の6つのモデルプリセットを選択し、入力チャネルと貧血フラグ結合の有無を確認できます。",
    legendRbc: "赤血球 (B ch)",
    legendNc: "有核細胞 (R ch)",
    legendNuc: "細胞核 (G ch)",
    legendFat: "脂肪滴",
    panelRgbField: "合成 RGB 視野 (WSIx40)",
    panelRgbInput: "RGB カラー入力",
    panelRbcMask: "赤血球マスク (B ch)",
    panelNcMask: "有核細胞＋核 (R+G)",
    toggleCmdsField: "合成 cMDS（連銭形成）",
    toggleNormalField: "合成 Normal",
    presetAnemiaYes: "貧血共変量: ON（Hb < 10 g/dL を FC 層直前で結合）",
    presetAnemiaNo: "貧血共変量: OFF（画像特徴のみ）",
    presetDesc: {
      AI_RGB:
        "3チャネルのカラー視野（WSIx40）：染色色調・細胞質テクスチャ・輪郭情報をすべて保持します。",
      "AI_RGB+anemia":
        "カラー視野の特徴量に、FC 分類ヘッド直前で二値の貧血フラグを結合します。",
      AI_RBC:
        "Bチャネルの赤血球マスクのみ（WSIx40_mask）：染色色調を除き、赤血球の輪郭と空間配置（連銭形成等）を抽出します。",
      "AI_RBC+anemia":
        "赤血球二値マスクに貧血フラグを結合したモデル。Kaji et al. (2025) で最も高い精度・AUCを達成しています。",
      AI_NC:
        "R+Gチャネルの二値マスク（WSIx40_mask）：赤血球をマスクし、有核細胞と細胞核の輪郭のみを保持します。",
      "AI_NC+anemia":
        "有核細胞＋核の二値マスクに貧血フラグを結合したモデルです。",
    },

    aggCardTitle: "階層的患者集約（5視野の中央値）",
    aggCardSub:
      "視野ごとのパッチ平均の後に5視野の中央値を取る集約（train.py）が、1枚のアーチファクト視野に対して頑健であることを示す合成例です。",
    aggMedianLabel: "5視野中央値",
    aggMeanLabel: "単純平均",
    aggOutlierBtn: "外れ視野を移動",
    aggLegendNormal: "代表視野の平均スコア",
    aggLegendOutlier: "外れ・アーチファクト視野",

    s2Kicker: "Stage 2 · 合成特徴モデル",
    s2Title: "形態特徴空間とロジスティック決定境界",
    s2Desc:
      "合成クラスの分離度・相対特徴重み・症例数・ノイズ・分類閾値を調整できます。L2正則化付きロジスティック回帰を合成学習コホート（N例）に対して Newton-Raphson 法（IRLS＋Armijo 直線探索、Float64Array）で解き、独立した合成テストコホート（N例）で評価します。表示されるデータ点・指標はすべて説明用の合成データです。",

    ctrlTitle: "合成コホート・モデルパラメータ",
    ctrlSub: "学習コホートで再学習し、独立テストコホートで即時評価します。",
    lblSeparation: "クラス分離度 (Δ)",
    lblWRbc: "相対 赤血球重み (w₁)",
    lblWNuc: "相対 核・輪郭重み (w₂)",
    lblSamples: "各分割の合成症例数 (N)",
    lblNoise: "特徴ノイズ (σ)",
    lblThreshold: "分類閾値 (τ)",
    lblUseAnemia: "貧血フラグを含める (+anemia 共変量)",
    btnResample: "シード変更",
    btnReset: "初期値に戻す",
    eqCaption: "Newton-Raphson (IRLS) ロジスティック回帰（正則化 λ/(2N)·‖θ₁:‖², λ = 0.05）：",

    scatterTitle: "2次元合成テスト特徴空間と決定境界",
    scatterSub:
      "背景の濃淡は閾値 τ に対する予測側と距離を示します（+anemia 有効時は anemia = 0.5 で評価）。実線／破線は貧血 = 1／0 の p = τ 境界です。",
    axisX: "合成 赤血球クラスタ / 連銭指標 (x₁)",
    axisY: "合成 核 / 輪郭指標 (x₂)",
    legNormalNoAnemia: "Normal (貧血なし)",
    legNormalAnemia: "Normal (貧血あり)",
    legCmdsNoAnemia: "cMDS (貧血なし)",
    legCmdsAnemia: "cMDS (貧血あり)",
    legBoundary: "p = τ 境界",
    legBoundaryAnemia: "p = τ (貧血=1)",
    legBoundaryNoAnemia: "p = τ (貧血=0)",

    rocTitle: "テスト経験 ROC 曲線と動作点",
    rocSub:
      "独立な合成テストコホート上の同率スコア厳密処理 ROC 曲線と閾値 τ の動作点。+anemia 有効時は形態のみの曲線を重ね、参考値として DeLong 検定を表示します。",
    delongPrefix: "参考 DeLong 検定（+anemia 対 形態のみ、独立テスト）",
    ariaMask: "合成骨髄 RGB 視野と選択モデルプリセットの入力マスクチャネルの比較図",
    ariaAgg: "合成5視野パッチスコアの中央値集約と単純平均の比較図",
    ariaScatter: "独立合成テストコホートの2次元形態特徴散布図とロジスティック決定境界",
    ariaRoc: "独立合成テストコホート上の経験 ROC 曲線と現在閾値の動作点",
    rocAxisX: "偽陽性率 (1 − 特異度)",
    rocAxisY: "真陽性率 (感度)",
    rocFullLabel: "現在のモデル",
    rocBaseLabel: "形態特徴のみ",

    mAuc: "ROC AUC",
    mAcc: "正解率",
    mSens: "感度",
    mSpec: "特異度",
    mF1: "F1 スコア",
    mLoss: "対数損失",

    cmTitle: "混同行列（閾値 τ）",
    cmActualNeg: "実ラベル Normal (0)",
    cmActualPos: "実ラベル cMDS (1)",
    cmPredNeg: "予測 Normal",
    cmPredPos: "予測 cMDS",

    stratTitle: "貧血層別化指標（Table 3 形式）",
    stratSubgroup: "サブグループ",
    stratAll: "全症例",
    stratWithAnemia: "貧血あり",
    stratWithoutAnemia: "貧血なし",
    stratN: "n",
    stratPrec: "適合率",
    stratRec: "再現率",
    stratF1: "F1",
    stratAcc: "正解率",

    s3Kicker: "Stage 3 · 引用情報・関連リソース",
    s3Title: "原著論文・関連リポジトリ・CLI クイックスタート",
    s3Desc:
      "ソースコード・合成コホート生成・PyTorch 学習パイプライン・DeLong 検定・Grad-CAM++ 可視化は GitHub リポジトリで公開しています。臨床 WSI 画像や患者データは一切含みません。",

    citeTitle: "引用情報 (CITATION.cff)",
    btnCopyBib: "BibTeX をコピー",
    copied: "コピーしました。",
    copyFailed: "手動で選択してコピーしてください。",
    linksTitle: "関連リポジトリ・Web デモ",
    linkSiblingDemo: "MyelodysplasticSyndrome — Web デモ",
    linkSiblingRepo: "MyelodysplasticSyndrome — GitHub",
    linkThisRepo: "MDS_WSI — GitHub リポジトリ",
    linkDoi: "Leukemia Research 157, 107923 (DOI)",
    cliTitle: "Python CLI クイックスタート（合成コホート）",
    dataNoteTitle: "データ公開方針",
    dataNoteBody:
      "本ページはブラウザ内で生成した説明用の合成データのみで動作します。論文記載の臨床骨髄塗抹画像データセットは、合理的な請求に基づき責任著者より提供されます。",

    footerLeft: "MDS_WSI · MIT License · Shizuo Kaji ほか",
    footerRight:
      "本インターフェースおよびリポジトリ整備には Google Gemini・Claude を利用しました。",
  },
};
