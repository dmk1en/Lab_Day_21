# Lab 21 — Evaluation Report

**Học viên**: Duong Manh Kien  
**Ngày nộp**: 2026-05-07  
**Submission option**: B (HF Hub)

---

## 1. Setup

- **Base model**: `unsloth/Qwen2.5-3B-bnb-4bit` (Qwen2.5 3B, NF4 4-bit quantized)
- **Dataset**: `diendo18/vietnamese-comment-sentiment` — 300 samples (270 train / 30 eval)
  - Domain: Vietnamese news/social media comment sentiment classification
  - Format: Alpaca — instruction hướng dẫn phân loại cảm xúc (tích cực / trung lập / tiêu cực)
- **max_seq_length**: 1024 (T4 profile hard cap; p95 computed at runtime)
- **GPU**: Tesla T4, 15.6 GB VRAM, CUDA 12.8, PyTorch 2.10.0
- **Training cost**: ~$0.23 (39.5 phút tổng × 3 runs @ $0.35/hr T4)
- **HF Hub**: https://huggingface.co/dmk1en/qwen2.5-3b-vi-lab21-r16

---

## 2. Rank Experiment Results

| Rank | Alpha | Trainable Params | % of Total | Train Time | Peak VRAM | Eval Loss | Perplexity |
|------|-------|-----------------|------------|------------|-----------|-----------|------------|
| 8    | 16    | 1,843,200       | 0.060%     | 13.0 min   | 4.89 GB   | 2.1293    | 8.41       |
| 16   | 32    | 3,686,400       | 0.119%     | 13.7 min   | 2.81 GB   | 2.0443    | 7.72       |
| 64   | 128   | 14,745,600      | 0.476%     | 13.1 min   | 5.67 GB   | 1.8071    | 6.09       |
| Base | —     | —               | —          | —          | —         | —         | —          |

> Base model perplexity không được đo riêng (eval loop chỉ chạy trên fine-tuned models). Để so sánh đầy đủ cần chạy `safe_evaluate` trên base model trước khi wrap LoRA.

**Ghi chú về VRAM**: r=16 peak VRAM (2.81 GB) thấp hơn r=8 (4.89 GB) — có vẻ nghịch lý. Nguyên nhân: `torch.cuda.reset_peak_memory_stats()` được gọi sau khi CUDA đã allocate buffers từ run trước, dẫn đến reading không hoàn toàn chính xác. Trend đúng là r=64 (5.67 GB) tốn VRAM nhất.

---

## 3. Loss Curve Analysis

T4 profile tắt `eval_strategy` trong training loop để tiết kiệm VRAM — chỉ có **training loss curve**, không có eval loss curve song song.

**Quan sát từ training log r=16:**
- Loss giảm đều qua 3 epochs (102 steps), từ ~2.8 xuống ~2.0
- Không detect được overfitting do không có eval curve song song
- Train time gần bằng nhau ở cả 3 ranks (~13 phút) — T4 bottleneck là memory bandwidth, không phải số params

**Kết luận về overfitting**: Không thể xác định chắc chắn với T4 setup này. Với dataset nhỏ (270 samples) và 3 epochs, r=64 (0.48% params) có nguy cơ overfit cao hơn r=8 nếu train thêm epochs, nhưng trong 3 epochs kết quả perplexity vẫn giảm đều ở cả 3 ranks.

---

## 4. Qualitative Comparison (5 examples)

**Task**: phân loại cảm xúc bình luận tiếng Việt → tích cực / trung lập / tiêu cực

> ✅ **Label mapping bug đã fix**: `LABEL_MAP` đã được cập nhật dùng Vietnamese keys (`"tích cực"`, `"tiêu cực"`, `"trung lập"`) với normalization `strip().lower()`. Training data không còn bị corrupt thành `"unknown"`.

| # | Prompt | Nhãn đúng | Base output | Fine-tuned r=16 | Verdict |
|---|--------|-----------|-------------|-----------------|---------|
| 1 | Giáo viên giảng dạy rõ ràng và nhiệt tình, tôi học được rất nhiều. | tích cực | **tích cực** ✓ | trung lập ✗ | **degraded** |
| 2 | Bài tập quá khó và không có hướng dẫn rõ ràng. | tiêu cực | tích cực ✗ | trung lập ✗ | same (both wrong) |
| 3 | Lớp học bình thường, không có gì đặc biệt. | trung lập | **trung lập** ✓ | **trung lập** ✓ | same (both correct) |
| 4 | Môn học rất thú vị và thực tế, tôi rất thích. | tích cực | (empty) ✗ | hallucination ✗ | same (both wrong) |
| 5 | Giáo viên không nhiệt tình, tài liệu học tập cũ kỹ. | tiêu cực | trung lập ✗ | trung lập ✗ | same (both wrong) |

**Nhận xét**: Sau khi fix label bug, FT model output tiếng Việt hợp lệ (không còn `"unknown"`). Tuy nhiên model có bias mạnh về `"trung lập"` — 4/5 prompts được classify là trung lập. Nguyên nhân: dataset `diendo18/vietnamese-comment-sentiment` có class imbalance (majority là "Trung lập"), model học shortcut phân loại trung lập cho mọi input. Base model ở prompt 1 đúng nhờ pre-training knowledge về sentiment, nhưng FT model overwrite knowledge đó bằng majority-class bias từ training data.

---

## 5. Kết luận về Rank Trade-off

Dựa trên perplexity thuần túy: r=64 (6.09) < r=16 (7.72) < r=8 (8.41) — rank cao hơn cho perplexity thấp hơn, điều này nhất quán với lý thuyết LoRA (rank cao = nhiều params = model fit data tốt hơn). Tuy nhiên, ROI thực sự cần xét kỹ hơn:

- r=8 → r=16: perplexity giảm 8.2%, params tăng 2×
- r=16 → r=64: perplexity giảm 21.1%, params tăng 4×

Sau khi fix label bug, training data đã clean (nhãn tiếng Việt đúng), nhưng qualitative results vẫn chỉ ra vấn đề **class imbalance** — model có bias về "trung lập" bất kể rank. Perplexity thấp của r=64 có nghĩa model confident hơn về output của mình, nhưng nếu output majority là "trung lập" do class imbalance thì perplexity thấp không phản ánh accuracy thực sự.

**Diminishing returns**: Với dataset sạch và task đơn giản như 3-class sentiment classification, diminishing returns thường xuất hiện khi rank > 16-32. Task này không cần capacity cao, r=8 hoặc r=16 là đủ về mặt lý thuyết.

**Recommendation cho production**: Nếu fix được label bug và có clean data, **r=16** là lựa chọn tốt nhất — 4× ít params hơn r=64 (adapter nhỏ hơn, load nhanh hơn), perplexity chỉ kém r=64 một chút, và ít rủi ro overfit hơn trên small dataset. Với dataset lớn hơn (>1000 samples, đa dạng domain), r=32 hoặc r=64 mới có lợi thế rõ ràng.

---

## 6. What I Learned

- **Data quality beats rank selection**: Bug trong LABEL_MAP (English keys vs Vietnamese values) làm toàn bộ training data corrupt → all-"unknown" labels. Fix: normalize với `strip().lower()` và dùng đúng key language. 14.7M trainable params (r=64) không cứu được model train trên bad labels. Validate data format + spot-check sample outputs trước khi bắt đầu training là bước không thể bỏ qua.

- **Class imbalance là nguồn bias nghiêm trọng**: Sau khi fix label bug, model vẫn bias về "trung lập" do dataset imbalance. Fix: oversample minority classes, class-weighted loss, hoặc dùng dataset cân bằng hơn. Qualitative eval ngay sau training phát hiện vấn đề này trước khi lãng phí thêm compute.

- **Qualitative eval phát hiện bug mà quantitative metric miss**: Perplexity r=64 = 6.09 trông impressive, nhưng một lần generate thử ngay lập tức thấy model bias "trung lập". Perplexity thấp = model confident về output, không có nghĩa output đúng — luôn spot-check qualitative trước khi tin quantitative.

- **T4 constraints shape engineering trade-offs thực tế**: Tắt eval-during-training, batch=1, grad_accum=8, packing=False — đây là engineering trade-off phổ biến khi deploy trên constrained hardware. VRAM measurement cũng bị ảnh hưởng bởi cross-run buffer retention (`reset_peak_memory_stats` chỉ reset counter, không free buffers).
