# copytok-lab

Mô phỏng đồ chơi của bài báo **"Copying Verbatim Is Not Trivial: Token
Misalignment in Substring-Constrained Decoding"** (Docekal, Fajcik &
Smrz, arXiv:2612.28536, nộp 17/12/2026):
https://arxiv.org/abs/2612.28536

## Bài toán

Ép LLM copy nguyên văn bằng constrained decoding: output phải là
substring của input. Cách làm truyền thống token hoá input rồi chỉ cho
phép sinh các dãy con liên tục của dãy token đó — nhưng đoạn copy có thể
được token hoá khác đi (ví dụ đáp án đứng riêng là `P|aris`, còn trong
câu nó nằm trong token ` P|ar|is` vì dấu cách dính vào từ). Constraint
dựng trên token gốc do đó **chặn mất output hợp lệ**: bài báo đo được chỉ
23,4% đáp án vàng SQuAD còn sinh được theo cách này (LegalBench 83,8% vì
đáp án là thuật ngữ trong ngoặc kép, token hoá giống nhau ở hai chỗ), và
exact match SQuAD tụt 47,4 → 15,2 khi bỏ qua misalignment, trong khi xử
lý đúng đạt 48,6. Cách sửa: dựng suffix automaton (SAM) mức byte của
input rồi biên dịch thành chuyển đổi mức token trong thời gian/bộ nhớ
tuyến tính, cho phép **mọi token hoá của mọi substring**.

Repo này cài lại toàn bộ cơ chế ở quy mô đồ chơi với oracle chính xác:
BPE mức byte tự huấn luyện (pre-token hoá kiểu GPT: dấu cách đầu dính vào
từ), SAM byte + biên dịch token bằng cây tiền tố từ vựng (đối chiếu bản
ngây thơ thử mọi token), constraint token (subset construction trên vị
trí token của input), oracle liệt kê mọi substring/token hoá/dãy token
được phép, và một "mô hình đồ chơi" biết đáp án nhưng ưu tiên token hoá
chuẩn của chính nó, decode greedy/beam dưới từng constraint. Không có LLM
thật: số liệu tuyệt đối không so với bài báo, chỉ so cơ chế và thứ hạng.

## Chạy

```bash
python3 -m unittest discover -s tests -v          # 21 test
PYTHONPATH=. python3 benchmarks/bench_copytok.py  # 15 bảng, ~70 giây
```

## Phát hiện chính (đo được)

- **Tái lập thứ hạng của bài báo.** Task kiểu SQuAD (đáp án không có dấu
  cách đầu): chỉ 12,5% đáp án vàng còn sinh được dưới constraint token
  (bài báo 23,4%), EM tự do 0,483 → constraint token 0,092 → constraint
  byte (bản sửa) 0,550 (bài báo 47,4 → 15,2 → 48,6). Task kiểu
  LegalBench (thuật ngữ trong ngoặc kép): producible 100% (bài báo
  83,8%) và constraint token = byte = 0,412, đều **thắng** tự do 0,325 —
  constraint còn lái mô hình về đúng thuật ngữ, đúng như bài báo ghi.
- **Mô hình hoàn hảo vẫn bị chặn.** Knowledge vô hạn, nhiễu 0: EM tự do và
  byte đều 1,000 nhưng constraint token kẹt đúng trần producible 0,113.
  Beam rộng 1 → 8 nâng EM tự do/byte 0,450 → 0,733, EM token đứng yên
  0,067: tìm kiếm không cứu được thứ constraint đã cấm.
- **Vocab càng lớn, misalignment càng nặng, có vách.** Producible theo số
  merge BPE: 0 merge (byte thuần) 1,000; 50 merge 0,938; 80 merge sụp
  0,225; 300 merge 0,013; 600 merge 0,000. EM token đi theo (0,675 →
  0,000) trong khi EM byte giữ quanh 0,51–0,68. Token dài hơn = nhiều
  biên bị nuốt hơn.
- **Chỉ cần một đầu span lệch biên là gần như hết sinh được.** Span ngẫu
  nhiên: cả hai đầu khớp biên token → producible 1,000; đầu khớp cuối
  lệch → 0,024; đầu lệch (dù cuối khớp) → 0,000. Theo độ dài span,
  producible chỉ 0,17–0,28 ở mọi độ dài 2–40 byte.
- **Đáp án có nhiều token hoá nhưng constraint token nhận gần như không
  cái nào.** `John Rodriguez` có 96 token hoá hợp lệ, constraint token
  nhận 0; `Paris` 5 token hoá, nhận 0. Constraint byte nhận tất cả
  (kiểm chứng liệt kê đầy đủ trong test).
- **SAM + biên dịch đúng tuyến tính.** 100 → 32.000 byte: states/byte
  ổn định ~1,57 (≤ 2n−1), token transitions ~3,2/byte; biên dịch bằng cây
  tiền tố nhanh hơn bản ngây thơ ~3,6 lần ở mọi quy mô (848 ms so 3.057 ms
  tại 32.000 byte, Python đồ chơi). Mask decode: constraint byte tra bảng
  sẵn 0,1 µs/call so constraint token 15 µs (subset construction mỗi
  bước) và tự do 22 µs — trả chi phí biên dịch một lần, mỗi bước rẻ hơn.
- **Vị trí span quyết định constraint token giúp hay hại.** Copy quanh
  anchor: gold bắt đầu ngay đầu context (khớp biên) thì constraint token
  thắng cả bản sửa (Hit 0,567 so 0,433, exact 0,533 so 0,400); gold bắt
  đầu giữa câu thì sụp (Hit 0,117, exact 0,050) dưới cả tự do — khớp
  phát hiện anchor của bài báo (bỏ sửa thì tệ hơn không constraint).
- **Miền dữ liệu đổi mức hại.** Producible: thuật ngữ ngoặc kép và URL/id
  1,000; ngày/số và định danh code 0,667; tiếng Việt có dấu (BPE chỉ học
  tiếng Anh) 0,333; tên tiếng Anh giữa câu 0,100. EM token tụt theo đúng
  thứ tự đó, EM byte không.
- **EOS kiểu Guidance tự làm hại.** Thay token bị cấm bằng EOS thay vì
  chuẩn hoá lại trên token được phép: EM byte 0,500 → 0,412, EM token
  0,050 → 0,037 (bài báo: Guidance hay dừng sớm/output rỗng).
- **Nguyên văn ≠ đúng chỗ, và lặp lại cứu constraint token một phần.**
  Thêm câu gây nhiễu giống hệt cấu trúc: EM byte giữ ~0,45–0,53 nhưng
  substring luôn 1,000 — bảo đảm nguyên văn không chọn hộ occurrence đúng.
  Ngược lại EM token *tăng* 0,017 → 0,083 khi có 8 câu tương tự, vì đáp
  án xuất hiện thêm ở vị trí khớp biên.
- **Context dài: producible không đổi, chi phí biên dịch là giá phải
  trả.** Thêm 0 → 40 câu đệm (~5,9 KB): producible giữ 0,125, EM token
  giữ 0,025, nhưng thời gian đánh giá 40 task tăng 0,5 → 8,6 giây do
  biên dịch lại SAM cho mỗi context — đúng đánh đổi offline/online bài
  báo mô tả (biên dịch lại chỉ khi nguồn đổi).
- Lưu ý đồ chơi: tỉ lệ substring của decode tự do bị thổi phồng (mô hình
  đồ chơi có thưởng cho việc copy span trong context), và producible
  SQuAD-like thấp hơn bài báo vì đáp án đồ chơi luôn đứng sau dấu cách.
  Phần đáng tin là oracle (producible, token hoá, kích thước SAM) và thứ
  hạng giữa ba constraint.

## Cấu trúc

- `copytok_lab/core.py` — BPE byte, SAM, biên dịch token, hai constraint,
  oracle producible/token hoá, mô hình đồ chơi + decode greedy/beam,
  sinh task SQuAD-like/LegalBench-like/anchor.
- `tests/test_core.py` — 21 test: roundtrip BPE, SAM nhận đúng substring,
  biên dịch cây tiền tố = bản ngây thơ, constraint byte nhận mọi token
  hoá, constraint token là tập con thực sự, mô hình hoàn hảo vẫn bị chặn.
- `benchmarks/bench_copytok.py` — 15 bảng trên.

## English summary

Toy simulation of arXiv:2612.28536 (token misalignment in
substring-constrained decoding). A from-scratch byte-level BPE, a byte
suffix automaton compiled into token transitions via a vocabulary prefix
tree, the traditional input-token constraint, exact enumeration oracles,
and a toy model that knows the answer but prefers its own canonical
tokenisation. It reproduces the paper's ordering: on SQuAD-like spans
only 12.5% of gold answers remain producible under the token constraint
(paper: 23.4%) and EM goes free 0.483 → token 0.092 → byte-fix 0.550
(paper: 47.4 → 15.2 → 48.6); on quoted-term (LegalBench-like) answers
producibility is 100% and both constraints beat free decoding. A perfect
model is still capped by producibility, beam search cannot rescue the
token constraint, producibility collapses past ~80 BPE merges, SAM size
stays ~1.57 states/byte with compiled masks ~150x cheaper per step than
the token constraint's subset construction, and mid-sentence anchor spans
collapse under the token constraint while context-initial spans benefit
from it.
