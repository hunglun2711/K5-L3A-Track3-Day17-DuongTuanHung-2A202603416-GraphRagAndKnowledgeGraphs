# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Dương Tuấn Hùng · **MSSV:** 2A202603416 · **Provider / model:** `LLM_PROVIDER=gemini` (Google AI Studio), `MODEL_STRONG=gemini-3.1-flash-lite`, `MODEL_FAST=gemini-3.5-flash-lite` (đơn giá cấu hình trong `.env`: strong `0.25 / 1.50`, fast `0.10 / 0.40` USD / 1M tokens in / out)

## 0. Đọc repo (mục 0.1)

1. **Tính công bằng của benchmark & cộng dồn token đa luồng:** Trong `kb/llm.py`, mọi hệ thống (`flat`, `agentic`, `wiki`, `graph`, `hybrid`, `closed_book`) đều đi qua cùng một hàm `chat()` với cùng `MODEL_STRONG`, `max_tokens` (nền `LLM_MIN_MAX_TOKENS=4096`), `ANSWER_SYSTEM` trong `flat_rag.generate()` và cùng cache `out/cache/llm_cache.jsonl` (cache hit vẫn phát lại `sec` gốc). Bộ đếm `Usage` được lưu theo từng thread (`threading.local()`); khi chạy song song qua `llm.imap()`, mỗi worker gọi `reset_usage()` đầu và cuối tác vụ rồi cộng gộp vào `Usage` của thread cha dưới `_lock` (`_merge()`). `benchmark.run_one()` tách riêng chi phí hệ thống với chi phí `judge()`.
2. **Metadata của một trang (`kb/crawl.py`):** mỗi tệp `data/raw/*.md` có `url`, `title`, `section`, `prev`, `next`, `links`, `symbols` cùng `slug` và `markdown`. `section`, `prev/next`, `links`, `symbols` được dùng ở **Part 5** (`deterministic_layer`) để dựng các cạnh `IN_SECTION`, `NEXT`, `LINKS_TO`, `MENTIONS`, `MEMBER_OF`; `links` và `next` còn dùng cho `tool_follow_links` ở **Part 3**, còn `section` dùng để lọc cặp khác section trong `find_near_duplicates()` ở **Part 4**.
3. **Các loại câu hỏi trong `data/questions.json` (25 câu):** `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2), `conflict` (1). Dự đoán ban đầu: flat RAG dễ thua ở `conflict` (vì top-k dễ chọn một phía hoặc thiếu trang mâu thuẫn), `cross_component` / `multi_hop` (thông tin rải trên 2–3 trang khác section) và `aggregation` (cần gom đủ nhiều mục trên một hoặc nhiều trang).

## 1. Khám phá corpus

| Section | Số trang | Section | Số trang |
|---|---|---|---|
| `timeline-js` | 24 | `best-practices` | 7 |
| `timeline-react` | 21 | `integrations` | 6 |
| `examples` | 13 | `about` | 5 |
| `features` | 12 | `graph-nexus` | 3 |
| `installing` | 10 | `site` | 1 |
| `basics` | 8 | **Tổng** | **110** |

- **Trang dài nhất:** `graph-nexus-timeline-js-api` (41.246 ký tự), tiếp theo là `graph-nexus-timeline-react-api` (34.757 ký tự). **Trang ngắn nhất:** `examples-teammessages` (105 ký tự).
- **Số cặp trang gần trùng (shingle 5 từ, Jaccard ≥ 0,5, khác section):** **16 cặp**, toàn bộ đều là `timeline-react-*` trùng lặp với `timeline-js-*`.
- **Top symbol xuất hiện ở nhiều trang nhất:** `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8), `Chart.merge` / `Chart.setProperties` / `Graph.neighbours` / `Chart.options` / `Chart.expand` (6 trang).
- **Nhận xét:** Corpus có mức trùng lặp chéo lớn giữa `timeline-js` và `timeline-react` khiến top-k chunk dễ bị chiếm chỗ bởi 2 bản sao cùng nội dung. Ngoài ra, một số thông tin quan trọng nằm rải rác ở nhiều section khác nhau (ví dụ tính tương tác giữa 3D view, map mode và combos) hoặc mâu thuẫn giữa trang tính năng (`pdf-export`) và trang kiến trúc/tích hợp (`security`, `third-party-libraries`), làm chunk retrieval đơn lẻ khó gom đủ mọi mảnh bằng chứng.

## 2. Chunking, BM25, flat RAG

Tổng số chunk toàn corpus: **`fixed` = 499 chunks**, **`heading` = 808 chunks**. Trên toàn bộ 23 câu có gold pages, gold-page recall top-6 tăng từ **0.920 (`fixed`)** lên **0.935 (`heading`)**.

| Câu hỏi | Gold page(s) | `fixed` top-6 có gold? | `heading` top-6 có gold? |
|---|---|---|---|
| `q01` | `graph-nexus-integrations-webgl` | 1/1 | 1/1 |
| `q04` | `basics-combos`, `basics-layout-basics` | 2/2 | 2/2 |
| `q06` | `features-self-links`, `features-graph-centrality` | 2/2 | 2/2 |
| `q10` | `features-3d-view`, `basics-map-mode` | 1/2 | 1/2 |
| `q11` | `features-pdf-export`, `about-security`, `integrations-third-party-libraries` | **2/3** | **3/3** |
| `q14` | `timeline-react-migration`, `timeline-js-migration` | 2/2 | 2/2 |
| `q17` | `features-aggregate-links`, `about-alpha-beta-features` | 2/2 | 2/2 |
| `q23` | `about-performance`, `basics-combos`, `basics-layout-basics` | 3/3 | 3/3 |

- **Vai trò của breadcrumb và tokenizer:** Breadcrumb (`Title > H2 > H3`) giữ nguyên ngữ cảnh phân cấp cho các section ngắn (như `PDF Export > Dependencies`), giúp BM25 khớp cả tên tính năng tổng quát lẫn tiểu mục khi đoạn văn bản bên trong ngắn hoặc dùng đại từ. Tokenizer tách theo dấu chấm và `camelCase` (`GraphNexus.webGLSupport` → `graphnexus`, `webglsupport`, `web`, `gl`, `support`) giúp truy vấn ngôn ngữ tự nhiên ("WebGL support") khớp trực tiếp với tên hàm API trong tài liệu.

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| `q01` (dừng bước 1) | 1 | `answer()` | Đủ ngữ cảnh ngay sau search ban đầu (`sufficient=True`) |
| `q07` (dùng `follow_links`) | 4 | `follow_links(graph-nexus-features-graph-centrality)` → `search("centrality measures directed undirected ...")` → `search("degree closeness centrality ...")` → `answer()` | Đủ ngữ cảnh (`sufficient=True`) sau khi bổ sung section `Betweenness` |
| `q24` (unanswerable) | 2 | `search("commercial license cost pricing")` → `search("pricing licensing cost")` | Bị kẹt: bước 2 không thêm chunk mới (`added=0`, `sufficient=False`) |

- **Chi phí so với `flat`:** Trung bình trên 25 câu, `agentic` gọi **2,2 LLM calls/câu** (+1,2 calls so với `1,0` của `flat`), tiêu thụ **1.887 input / 103 output tokens/câu** (tăng ~80% input token so với `1.050 / 71` của `flat`). Vì bước `judge()` dùng `MODEL_FAST` rất rẻ, chi phí trung bình làm tròn gần tương đương (`$0.000424` vs `$0.000370`), đổi lại độ trễ tăng từ `7,76s` lên `17,01s`.

## 4. Compiled wiki

- **Mâu thuẫn tìm được:** Lệnh `grep -l CONFLICT data/wiki/*.md` khớp tại `rendering-performance.md` (cũng ghi vào `data/wiki/_lint.md`) và `dependencies-security.md` (dùng bullet `*` nên không lọt vào `_lint.md` vốn lọc dấu `-`). Trích nguyên văn:
  - `data/wiki/rendering-performance.md`: `CONFLICT: graph-nexus-basics-architecture claims Nexus does not depend on third-party libraries, but graph-nexus-about-security states that PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins.`
  - `data/wiki/dependencies-security.md`: `CONFLICT: The library is described as "dependency-free" [graph-nexus-timeline-js-architecture] while simultaneously requiring specific third-party plugins for certain features [graph-nexus-about-security, graph-nexus-integrations-third-party-libraries].`
- **Kiểm chứng trên trang gốc:** Hoàn toàn chính xác về mặt dữ liệu nguồn: `data/raw/graph-nexus-features-pdf-export.md` (mục `## Dependencies`) viết *"None. The PDF writer is built into Nexus..."*, trong khi `graph-nexus-about-security.md` (chú thích cuối mục) và `graph-nexus-integrations-third-party-libraries.md` khẳng định PDF export cần import `PDFKit` (và tuỳ chọn `SVG-to-PDFKit`).
- **Chi phí index wiki (`out/index_costs.json`):** **132 lời gọi LLM** (110 `fast` + 22 `strong`), **183.376 token vào / 33.341 token ra**, `536,2s` LLM time, chi phí **$0.0546**.

## 5. Knowledge graph

Tổng kích thước đồ thị sau cả 3 lớp: **809 node**, **3.195 cạnh**.

| Loại node / quan hệ | Số lượng | Lớp |
|---|---|---|
| `Page` / `Section` / `Symbol` / `Object` | 110 / 11 / 266 / 11 | deterministic |
| `Option` / `Feature` / `Value` / `Method` / `Library` / `Mode` / `Component` / `Event` | 100 / 70 / 64 / 56 / 46 / 33 / 29 / 13 | llm |
| `MENTIONS` / `LINKS_TO` / `MEMBER_OF` / `IN_SECTION` / `NEXT` | 434 / 347 / 256 / 110 / 95 (tổng 1.242) | deterministic |
| `CONFIGURED_BY` / `PART_OF` / `REQUIRES` / `DEFAULT_IS` / `ALTERNATIVE_TO` / `IGNORES` / `INCOMPATIBLE_WITH` / `REPLACED_BY` | 178 / 168 / 125 / 61 / 25 / 24 / 22 / 14 (tổng 617) | llm |
| `MENTIONED_IN` / `RELATED` | 824 / 512 (tổng 1.336) | derived |

- **Tỉ lệ triple bị loại (trên 625 triple thô):** sai ontology (quan hệ ngoài `RELATIONS`) **0,0%** (`0/625`), sai evidence (`evidence_ok` False) **1,3%** (`8/625`), tổng giữ lại **617 triple**.
- **3 triple hữu ích nhất:**
  1. `PDF chart export -[REQUIRES]-> PDFKit` (`[graph-nexus-about-security]`, *"Using PDF chart export requires importing PDFKit..."*)
  2. `map mode -[IGNORES]-> extents` (`[graph-nexus-basics-map-mode]`, *"The extents option is ignored..."*)
  3. `bind() -[REPLACED_BY]-> on()` (`[graph-nexus-basics-events-basics]`, *"It has been replaced with events system using on()"*)
- **1 triple sai lọt qua bộ lọc:** `Time Bar -[INCOMPATIBLE_WITH]-> map mode` (`[graph-nexus-basics-time-bar]`, evidence: *"the time bar works with a chart in map mode"*). **Vì sao lọt:** `evidence_ok()` chỉ kiểm tra chuỗi trích dẫn có xuất hiện nguyên văn trên trang hay không chứ không kiểm tra ngữ nghĩa khẳng định/phủ định giữa câu trích dẫn và tên quan hệ `INCOMPATIBLE_WITH`.

## 6. GraphRAG

- **`q11` (mâu thuẫn PDF):**
  - `graph` tạo subgraph **160 node / 410 cạnh**, chọn 6 trang: `graph-nexus-features-pdf-export`, `graph-nexus`, `graph-nexus-timeline-js-export`, `graph-nexus-basics-architecture`, `graph-nexus-installing-graph-nexus-and-typescript`, `graph-nexus-integrations-third-party-libraries` (rơi `graph-nexus-about-security` khỏi top-6 trang, dù fact `PDFKit` của trang này vẫn xuất hiện trong danh sách Graph facts).
  - `flat` top-6 lấy được cả 3 gold pages (`third-party-libraries`, `about-security`, `pdf-export`). `hybrid` kết hợp cả hai và đạt recall 100%, nhưng cả `graph` lẫn `hybrid` đều thiên về trả lời `PDFKit` (0.5 điểm) thay vì nhấn mạnh mâu thuẫn vì đoạn passage chọn cho `pdf-export` ưu tiên phần export tổng quát hơn mục `Dependencies`.
- **Bỏ hub cut-off (`HUB_DEGREE=40` → `∞`):** Trên `q11`, subgraph phình từ **160 node / 410 cạnh** lên **316 node / 946 cạnh** (gấp ~2,3 lần); trên `q10`, tăng từ **284 node / 723 cạnh** lên **579 node / 1.585 cạnh** (>70% toàn đồ thị). Vì `textualize()` giới hạn `MAX_FACTS=40` và `MAX_PAGES=6`, chất lượng câu trả lời không đổi nhưng chi phí duyệt đồ thị và nguy cơ nhiễu cạnh tăng mạnh.

## 7. Benchmark

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 30% | 0% | 10.69 | 1.0 | 40 / 89 | 0.0001 | 0 |
| flat | 94% | 93% | 7.76 | 1.0 | 1050 / 71 | 0.0004 | 0 |
| agentic | 98% | 92% | 17.01 | 2.2 | 1887 / 103 | 0.0004 | 0 |
| wiki | 64% | 93% | 7.81 | 1.0 | 1251 / 52 | 0.0004 | 0 |
| graph | 88% | 80% | 9.43 | 1.0 | 2695 / 62 | 0.0008 | 0 |
| hybrid | 94% | 98% | 6.28 | 1.0 | 2924 / 68 | 0.0008 | 0 |

1. **Hệ thống thắng ở từng loại câu:**
   - `agentic` dẫn đầu tổng thể (**98%**) và thắng tuyệt đối `aggregation` (**100%**), `single_hop` (**100%**), `multi_hop` (**100%**), `cross_component` (**100%**), `unanswerable` (**100%**). Ví dụ `q07` (`aggregation`): `flat` bỏ sót `Betweenness` (0.5đ), còn `agentic` chạy thêm vòng lặp `follow_links` + `search` để lấy đủ 3 độ đo centrality (1.0đ).
   - `wiki` thua mạnh ở các câu chi tiết (`64%`, ví dụ `q04` và `q22` mất chi tiết khi nén thành bài tổng hợp) nhưng **là hệ thống duy nhất đạt 100% ở `conflict` (`q11`)** nhờ mục `CONFLICT:` được biên dịch sẵn.
   - `graph` mạnh ở `multi_hop` (**100%**) nhưng tụt ở `cross_component` (**67%**) và `single_hop` (**92%**) do `q14` và `q19` bị seed chung chung (`ent:component`, `ent:react`) đẩy gold page ra ngoài `MAX_PAGES=6`; `hybrid` khắc phục triệt để điểm này, đạt **98% recall** và **94% accuracy**.
2. **Recall có giải thích được accuracy không?** Tương quan thuận ở mức vĩ mô (`closed_book` 0% recall → 30%, các hệ thống ≥80% recall → 88–98%), nhưng **không đủ ở mức từng câu**: ở `q07` (`flat`, `graph`, `hybrid`) và `q11` (`flat`), `recall = 1.0` nhưng chỉ đạt `0.5` vì BM25 chỉ gắn 1 hoặc vài chunk của trang đó mà bỏ sót đúng tiểu mục cần thiết (`## Betweenness` hoặc `## Dependencies`).
3. **Điểm hoà vốn của `wiki` / `graph`:** Chi phí index lần lượt là **$0.0546** (`wiki`) và **$0.0990** (`graph`). Tuy nhiên, chi phí mỗi câu hỏi của cả `wiki` (**$0.000391/q**, 1.251 token vào) và `graph` (**$0.000766/q**, 2.695 token vào) đều **cao hơn** `flat` (**$0.000370/q**, 1.050 token vào). Do hiệu tiết kiệm $\Delta\text{cost} < 0$, **cả `wiki` và `graph` đều không bao giờ hoà vốn so với `flat`** trên cấu hình `heading_chunks` top-6 hiện tại.
4. **Kiểm tra tay 5 câu của judge & bootstrap 95% CI:**
   - Kiểm tra tay 5 câu (`flat q11`, `wiki q11`, `flat q07`, `agentic q07`, `flat q12`): **đồng ý 4/5 (80%)** hoàn toàn; riêng `wiki q11` được judge cho `1.0` hơi rộng tay vì `wiki` đối chiếu trang `timeline-js-architecture` vs `about-security` thay vì nêu đích danh trang `pdf-export`. Khi judge cùng model (`gemini-3.1-flash-lite`) với generator, có nguy cơ thiên lệch tự ưu tiên văn phong/câu trả lời dài (ví dụ `agentic` dài hơn `flat`).
   - **Bootstrap 95% CI (1.000 lần lấy mẫu lại, n=25):** `agentic − flat` = `+4,0%` (`CI = [0,0%, +10,0%]`, chứa 0); `flat − graph` = `+6,0%` (`CI = [-4,0%, +18,0%]`, chứa 0); `flat − wiki` = `+30,0%` (`CI = [+16,0%, +46,0%]`, không chứa 0); `flat − closed_book` = `+64,0%` (`CI = [+48,0%, +80,0%]`, không chứa 0). Với `n=25`, chỉ các chênh lệch lớn (~16+ điểm %) mới tách khỏi 0 rõ rệt.
- **Giới hạn:** Cỡ mẫu nhỏ (25 câu, đặc biệt `conflict` n=1, `aggregation` n=2), đo một lần chạy (`cache` cố định câu trả lời), judge cùng họ model với generator, và giá token theo bảng niêm yết cấu hình trong `.env`.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **`flat` với `heading_chunks` làm mặc định và nâng cấp lên `agentic` cho các truy vấn phức tạp**, vì trên 25 câu thực nghiệm `flat` đã đạt **94% accuracy** với chỉ **1 LLM call (~1.050 token, \$0.0004/câu)** và không tốn chi phí dựng/cập nhật index. Khi câu hỏi cần tổng hợp nhiều tiểu mục hoặc đối chiếu nhiều trang (`q07`), `agentic` nâng accuracy lên **98%** mà không cần bảo trì đồ thị hay wiki. Chỉ nên đầu tư thêm **compiled wiki** (hoặc chạy kiểm toán định kỳ) khi tài liệu có nhiều mâu thuẫn chéo cần phát hiện (`q11`), còn **GraphRAG / hybrid** chỉ đáng chi phí (\$0.099 index + gấp đôi token lúc hỏi) nếu bài toán nặng về suy luận quan hệ nhiều bước vượt xa những gì BM25 tìm được."*

## 9. Phần mở rộng (Bonus: Global Summaries)

- **Triển khai (`kb/global_rag.py`):** Chiếu đồ thị `out/graph.json` sang vô hướng (bỏ cạnh cấu trúc `IN_SECTION`, `NEXT`, `MEMBER_OF`), phân cụm bằng `nx.community.louvain_communities(..., seed=42)` thu được **18 cộng đồng** (kích thước 3–197 node). Tóm tắt 18 cộng đồng bằng `MODEL_FAST` tốn **18 calls, 22.280 in / 5.642 out tokens ($0.0045)** và chạy map-reduce trên 2 câu `aggregation`:
  - `q07`: **0.5 điểm** (recall `1.0`, 19 calls, 8.754 in / 312 out tokens, `$0.00109`) — tóm tắt cộng đồng gộp nhầm `Degree`/`Closeness` (`direction:'any'`) vào nhóm có hướng.
  - `q21`: **0.0 điểm** (recall `0.0`, 19 calls, 8.559 in / 192 out tokens, `$0.00096`) — bảng liệt kê 17 ngôn ngữ không được trích đủ thành triple lúc dựng đồ thị nên bị mất khi tóm tắt.
- **Kết luận:** Trên `aggregation` (`n=2`), Global Summaries đạt **25%**, thấp hơn `flat` (**75%**) và `agentic` (**100%**), khẳng định lý thuyết rằng Global Summaries phù hợp với câu hỏi chủ đề toàn cục (sensemaking) hơn là câu liệt kê chi tiết nằm trong một trang cụ thể.
