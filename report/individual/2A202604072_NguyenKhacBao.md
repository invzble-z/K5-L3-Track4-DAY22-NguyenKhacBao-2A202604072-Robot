# Báo cáo Day 22 · Nhánh Robot · Nhận thức 3D

Họ tên: Nguyễn Khắc Bào  ·  MSSV: 2A202604072  ·  Ngày: 08/12/2026

Số liệu lấy từ `src/robot/results.json`, `src/robot/results/*.csv` và `src/robot/results/ground_choice.json` (sinh bởi mã nộp trên Python 3.12.0, NumPy 2.5.5).

## 1. Depth và median scaling

| predictor `noisy` | AbsRel | RMSE (m) | δ1 | scale |
|---|---|---|---|---|
| none | 0.2000 | 1.1610 | 0.4993 | 1.0000 |
| median | 0.0419 | 0.2994 | 1.0000 | 1.2671 |

Sai số 3D sau căn chỉnh: `xyz_median_m` = 0.1503 m, `xyz_p95_m` = 0.6909 m (predictor `noisy`, 69870 pixel hợp lệ; sai số round-trip `backproject -> project_points` đạt `0.0000 m`). Robot sai tối đa bao nhiêu mét với 95 % điểm? Vì sao phải nhân median khi chấm, và vì sao số sau median scaling không phải là độ chính xác khi chạy thật?

Với 95 % số điểm 3D sau khi căn chỉnh, robot sai tối đa **0.6909 m** (khoảng 69.1 cm), cao gấp 4.6 lần so với trung vị (`0.1503 m`). Phải nhân median khi chấm vì ước lượng độ sâu từ một ảnh đơn (monocular depth) có tính bất định về thang đo tuyệt đối (scale ambiguity); ở đây predictor `noisy` bị lệch hệ số nhân toàn cục khoảng 0.8 lần cộng nhiễu 5 %. Nhân `scale = median(gt) / median(pred) = 1.2671` (xấp xỉ `1 / 0.8`) giúp loại bỏ độ lệch tỉ lệ toàn cục để phản ánh đúng chất lượng cấu trúc tương đối của dự đoán: AbsRel giảm từ `0.2000` xuống `0.0419`, RMSE giảm từ `1.1610 m` xuống `0.2994 m` và δ1 tăng từ `0.4993` lên `1.0000` (`0.999971`). Tuy nhiên, con số sau median scaling **không phải** độ chính xác khi vận hành thật vì phép tính `scale` phải dùng ground truth dày của chính khung hình đó (oracle), thứ không tồn tại trên robot ngoài thực tế. Nếu không có cảm biến đo mét phụ trợ để căn tỉ lệ trực tuyến, độ chính xác thực tế chỉ tương đương hàng `none` (AbsRel `0.2000`, RMSE `1.1610 m`, hơn một nửa pixel vượt ngưỡng δ1), hoàn toàn không an toàn để tránh va chạm.

## 2. Mô hình tương đối và điểm thưa

| predictor `relative` | AbsRel | δ1 |
|---|---|---|
| none | 0.7454 | 0.0000 |
| median | 0.1222 | 0.9434 |
| lsq_depth | 0.0786 | 0.9241 |
| lsq_disparity | 0.0397 | 1.0000 |

Vì sao `lsq_disparity` tốt hơn? Mô hình metric cần căn chỉnh thế nào?

Predictor `relative` mô phỏng các mô hình depth tương đối (như Depth Anything V2 bản relative hoặc MiDaS), xuất **inverse depth (disparity)** theo dạng affine `pred = a / gt + b` (chỉ xác định sai khác một phép tỉ lệ và tịnh tiến trong không gian nghịch đảo độ sâu do hàm loss bất biến scale/shift trên disparity). Vì hàm nghịch đảo $z = 1 / (s \cdot d + t)$ là phép biến đổi phi tuyến theo độ sâu, chỉ nhân một tỉ lệ trên depth (`median`, AbsRel `0.1222`, RMSE `0.8510 m`) hoặc khớp tuyến tính trực tiếp trên depth (`lsq_depth`, AbsRel `0.0786`, RMSE `0.3516 m`) đều không thể khử hết thành phần dịch chuyển `b` và để lại sai số hệ thống. Khi khớp bình phương tối thiểu trong không gian disparity (`lsq_disparity`: tìm `s = 0.3297`, `t = -0.0635` sao cho `s * pred + t ≈ 1 / gt` rồi lấy nghịch đảo), mô hình sinh dữ liệu được đảo ngược chính xác, kéo AbsRel xuống `0.0397`, RMSE xuống `0.2804 m`, δ1 đạt `1.0000` (`0.999971`) và `xyz_p95_m` đạt `0.6856 m`. Đối với **mô hình metric**, đầu ra đã có đơn vị mét nên trước hết phải báo cáo hàng `none` (không căn theo GT) để phản ánh đúng độ chính xác khi chạy thật; nếu mô hình metric bị lệch thang đo nhẹ giữa các môi trường hoặc tiêu cự khác nhau, chỉ cần căn một hệ số tỉ lệ (`median` hoặc căn theo các điểm đo thưa từ cảm biến) chứ không cần khớp affine trên disparity.

**2b.** Căn chỉnh chỉ bằng điểm LiDAR thưa (`sparse_align`, predictor `relative`):

| căn bằng | % pixel | AbsRel | xyz_p95 (m) |
|---|---|---|---|
| gt_dense | 90.98 | 0.0397 | 0.6929 |
| sparse, mỗi 6 hàng | 7.54 | 0.0397 | 0.6933 |
| sparse, mỗi 12 hàng | 3.76 | 0.0398 | 0.6946 |
| sparse, mỗi 24 hàng | 1.88 | 0.0399 | 0.6944 |

Mật độ thấp nhất chấp nhận được? Vì sao kết luận có thể không giữ trên dữ liệu thật?

Trong thí nghiệm mô phỏng trên seed 0–4, mật độ thấp nhất là **1.88 % pixel (mỗi 24 hàng, mỗi 2 cột)** vẫn hoàn toàn chấp nhận được: AbsRel chỉ tăng `0.00013` (`0.0397 -> 0.0399`) và `xyz_p95` chỉ tăng `0.0015 m` (`0.6929 -> 0.6944 m`), gần như tương đương dùng toàn bộ GT dày (`90.98 %` pixel). Điều này đạt được vì bài toán chỉ cần ước lượng 2 ẩn toàn cục `(s, t)` trong khi 1.88 % ảnh `320 × 240` vẫn cung cấp khoảng 1.440 điểm neo phân bố đều khắp ảnh với nhiễu độc lập từng pixel. Tuy nhiên, kết luận "chỉ cần ~1.9 % điểm là đủ" **có thể không giữ vững trên dữ liệu thật** vì ba lý do: (1) điểm LiDAR thật không rải đều theo lưới mà tập trung ở một số vòng quét ngang (thường dồn trên mặt đường hoặc dải độ sâu hẹp), làm bài toán khớp `(s, t)` bị suy biến theo chiều sâu; (2) sai số hiệu chuẩn ngoại tham số camera–LiDAR, lệch đồng bộ thời gian khi robot di chuyển và lỗi che khuất tại mép vật tạo ra nhiều điểm ngoại lai (outliers) có tương quan không gian khiến nghiệm bình phương tối thiểu bị kéo lệch mạnh khi số điểm ít; (3) đầu ra của mô hình depth học sâu ngoài đời thực có sai số phi tuyến cục bộ theo từng vùng cảnh chứ không chỉ sai khác một phép affine toàn cục kèm nhiễu trắng.

## 3. Ngưỡng mặt đường

| threshold | ground_recall | object_points_lost | low_obstacle_points_lost |
|---|---|---|---|
| 0.1 | 0.9665 | 0.0270 | 0.2286 |
| 0.15 | 0.9883 | 0.0505 | 0.4390 |
| 0.2 | 0.9957 | 0.0759 | 0.5866 |
| 0.3 | 0.9999 | 0.1291 | 0.9798 |

Nhận xét đánh đổi. Ngưỡng nào chấp nhận được cho robot phải tránh vật thấp?

Mặt đường tổng hợp có độ dốc và độ cong nhẹ (`curvature`), trong khi RANSAC chỉ khớp một mặt phẳng phẳng duy nhất. Khi tăng `threshold` từ `0.1 m` lên `0.3 m`, mặt phẳng bao phủ được cả vùng đường hơi cong ở xa nên `ground_recall` tăng từ `0.9665` lên `0.9999`, giảm mạnh các mảng mặt đường sót lại gây false positive. Nhưng đánh đổi là mặt phẳng dày lên sẽ cắt dần vào phần chân của ô tô/người (`object_points_lost` tăng từ `2.70 %` lên `12.91 %`) và đặc biệt **xóa sổ chướng ngại thấp** (cao `0.20–0.35 m`): `low_obstacle_points_lost` tăng từ `22.86 %` (`0.1 m`) lên `43.90 %` (`0.15 m`), `58.66 %` (`0.2 m`) và vọt lên **`97.98 %`** ở `0.3 m`. Với một robot phải tránh vật thấp, **ngưỡng `0.3 m` là không thể chấp nhận** vì làm robot gần như mù hoàn toàn trước vật cản cao 20–35 cm. Ngưỡng chấp nhận được nằm trong khoảng **`0.15 m` đến tối đa `0.20 m`**: chọn `0.15 m` nếu ưu tiên an toàn tối đa cho vật thấp (giữ được `56.1 %` điểm vật thấp và `94.95 %` điểm vật chính, chấp nhận nhiều mảnh đường dư hơn), hoặc chọn `0.20 m` khi cần tách mặt đường sạch hơn hẳn (`ground_recall = 0.9957`) mà vẫn còn giữ khoảng `41.3 %` số điểm đỉnh của chướng ngại thấp để phát hiện.

## 4. DBSCAN và box

Số box mỗi khung so với số box nhãn. Khi nào DBSCAN gộp hoặc tách vật? `eps` nên đổi theo khoảng cách thế nào?

Trên tập giữ lại seed 5–9, cấu hình mặc định `(threshold = 0.15, eps = 0.6)` sinh trung bình **38.2 box/khung** so với chỉ **9.2 box nhãn/khung** (gấp 4.15 lần, gồm `37` TP và `154` FP, precision chỉ đạt `0.1937`). Ngay cả khi tăng ngưỡng mặt đường và bán kính gom cụm lên `(0.2, 0.8)`, số box vẫn là **20.8 box/khung** so với `9.2` box nhãn (`67` FP, precision `0.3558`). Số box dự đoán lớn hơn rất nhiều so với box nhãn do ba nguyên nhân: (1) thuật toán chỉ gom cụm hình học không phân loại nên mọi vật cản không có nhãn trong cảnh (**cột, bức tường dài và chướng ngại thấp**) đều thành box và bị tính là FP; (2) các mảng mặt đường cong bị sót sau RANSAC (rất rõ ở `threshold = 0.10–0.15 m`, ví dụ `(0.10, 0.6)` trên seed 0–4 lên tới `82.2` box/khung) tự gom thành hàng chục box giả; (3) các vật dài như tường hoặc vật ở xa có điểm thưa bị chia thành nhiều cụm nhỏ.

DBSCAN **gộp hai vật (under-segmentation)** khi `eps` lớn hơn khoảng hở bề mặt giữa hai vật thể gần nhau (ví dụ người đi bộ đứng sát ô tô hoặc sát tường) hoặc khi còn điểm mặt đường sót làm cầu nối giữa hai vật. Ngược lại, DBSCAN **tách một vật (over-segmentation)** khi `eps` nhỏ hơn khoảng cách giữa các điểm lân cận trên cùng một vật thể — điển hình ở khoảng cách xa nơi tia LiDAR phân kỳ thưa dần, hoặc khi vật bị che khuất một phần tạo khe hở (trên tập tuning seed 0–4, `eps = 0.4 m` làm recall giảm từ `0.7105–0.7368` xuống `0.6316` do vật ở xa bị tách nhỏ hoặc rớt xuống dưới `min_points = 5`). Vì khoảng cách giữa hai tia LiDAR kề nhau tỉ lệ thuận với cự ly $r$ ($\Delta s \approx r \cdot \Delta\theta$), một giá trị `eps` cố định sẽ vừa quá lớn ở vùng gần (dễ gộp vật) vừa quá nhỏ ở vùng xa (dễ tách vật/mất recall). Do đó **`eps` nên tăng dần theo khoảng cách $r$** (ví dụ tăng tuyến tính theo $r$ với cận dưới $eps_{\min}$ hoặc chia vùng gần–trung–xa), hoặc gom cụm trực tiếp trong tọa độ cầu / ảnh khoảng cách (range image) theo độ phân giải góc của cảm biến.

## 5. Stereo và ảnh thật

| SGBM (chọn trên seed 0–4) | numDisparities | blockSize | độ phủ | AbsRel | xyz_p95 (m) |
|---|---|---|---|---|---|
| seed 5–9, có kết cấu | 32 | 7 | 0.8935 | 0.0428 | 0.6708 |
| seed 5–9, không kết cấu | 32 | 7 | 0.7721 | 0.2884 | 4.7306 |

| TUM | 1 % | 5 % | 10 % |
|---|---|---|---|
| nearest: RMSE / xyz_p95 | 0.1455 / 0.1416 | 0.0917 / 0.0537 | 0.0718 / 0.0329 |
| linear: RMSE / xyz_p95 | 0.1268 / 0.2621 | 0.0811 / 0.1179 | 0.0639 / 0.0718 |

Vì sao ảnh không kết cấu hỏng? Vì sao RMSE và p95 xếp hạng `nearest`/`linear` ngược nhau, và robot nên tin chỉ số nào?

Trên tập tuning seed 0–4 (với điều kiện độ phủ ≥ 0.8), cấu hình SGBM có `xyz_p95_m` nhỏ nhất là **`numDisparities = 32`, `blockSize = 7`** (độ phủ `0.8922`, AbsRel `0.0435`, `xyz_p95 = 0.6845 m`, độ sâu gần nhất đo được $z_{\min} = f \cdot B / 32 = 0.7794\text{ m}$); sang tập giữ lại seed 5–9 có kết cấu đạt độ phủ `0.8935`, AbsRel `0.0428` và `xyz_p95 = 0.6708 m`. Khi bỏ kết cấu (mặt màu phẳng), **SGBM hỏng nặng**: độ phủ tụt xuống `0.7721`, AbsRel tăng gần 7 lần lên `0.2884` và `xyz_p95` vọt lên `4.7306 m`. Nguyên nhân là SGBM dựa vào so khớp khối cường độ ảnh dọc cùng một hàng quét để tìm disparity; trên bề mặt phẳng đồng màu, nhiều vị trí dịch chuyển khác nhau cho chi phí so khớp giống hệt nhau khiến bộ lọc độ duy nhất (`uniquenessRatio`) loại bỏ nhiều pixel, còn các pixel còn lại bị ghép sai disparity tạo ra độ sâu sai lệch hàng mét.

Trên 8 khung ảnh thật TUM RGB-D (`freiburg1_xyz`, 240 × 320), ở cả 3 mật độ 1 %, 5 % và 10 %, `linear` luôn có **RMSE thấp hơn** `nearest` (`0.1268` vs `0.1455 m` ở 1 %; `0.0811` vs `0.0917 m` ở 5 %; `0.0639` vs `0.0718 m` ở 10 %), nhưng **`xyz_p95` lại tệ hơn khoảng 1.85–2.19 lần** (`0.2621` vs `0.1416 m`; `0.1179` vs `0.0537 m`; `0.0718` vs `0.0329 m`). Xếp hạng đảo ngược vì trên các mặt phẳng/bề mặt liên tục (phần lớn ảnh), nội suy tuyến tính giảm sai số mượt hơn nên kéo RMSE và trung vị xuống; nhưng tại **biên nhảy bậc độ sâu giữa vật tiền cảnh và nền hậu cảnh**, `linear` nội suy trung gian bắc cầu qua mép vật và sinh ra hàng loạt **điểm "bay" (flying pixels)** lơ lửng trong khoảng không với sai số 3D lớn, làm phồng mạnh phân vị đuôi `xyz_p95`. Ngược lại, `nearest` giữ nguyên giá trị của một trong hai bề mặt nên không tạo điểm bay giữa không trung. **Robot nên tin `xyz_p95` (ưu tiên `nearest` hoặc phương pháp bảo toàn biên hơn là `linear` thuần)** vì an toàn tránh va chạm phụ thuộc vào sai số đuôi xấu nhất và việc không sinh vật cản ảo chắn ngang đường đi.

## 6. Đề xuất và rủi ro

| Thiết lập | threshold | eps | P | R | F1 | low lost |
|---|---|---|---|---|---|---|
| mặc định, seed 5–9 | 0.15 | 0.6 | 0.1937 | 0.8043 | 0.3122 | 0.4547 |
| chọn trên seed 0–4, báo trên seed 5–9 | 0.2 | 0.8 | 0.3558 | 0.8043 | 0.4933 | 0.6321 |

Lý do chọn, và một rủi ro khi chuyển sang dữ liệu thật.

**Lý do chọn trên tập tuning seed 0–4:** Nếu chỉ nhìn thuần F1 trên seed 0–4, cặp `(threshold = 0.3, eps = 0.8)` cao nhất (`F1 = 0.5045`), nhưng lại làm mất tới **`97.98 %`** điểm chướng ngại thấp (`low_obstacle_points_lost = 0.9798`) và `12.91 %` điểm vật thể chính — F1 tăng cao một phần vì đã xóa nhầm hầu hết chướng ngại thấp (vốn không có nhãn box), tạo rủi ro va chạm nghiêm trọng cho robot. Trong các ngưỡng bảo toàn được vật thấp (`threshold ≤ 0.2`), cặp **`(threshold = 0.2, eps = 0.8)`** cho **Recall cao nhất (`0.7368`)**, **F1 cao nhất (`0.3333`)**, **mean IoU cao nhất (`0.4779`)**, tách mặt đường sạch (`ground_recall = 0.9957`, giảm số box mỗi khung từ `41.8` ở mặc định xuống `26.0`), đồng thời vẫn giữ lại `41.3 %` số điểm của chướng ngại thấp (`low_obstacle_points_lost = 0.5866`) và `92.4 %` điểm ô tô/người (`object_points_lost = 0.0759`). Đánh giá độc lập trên tập giữ lại seed 5–9 (lưu tại `src/robot/results/ground_choice.json`), cấu hình `(0.2, 0.8)` giữ nguyên Recall `0.8043`, tăng Precision từ `0.1937` lên `0.3558`, nâng F1 từ `0.3122` lên `0.4933` (+58 %), nâng mean IoU từ `0.4851` lên `0.4911`, giảm mạnh số box dư từ `38.2` xuống `20.8` box/khung và vẫn giữ `36.8 %` điểm chướng ngại thấp (so với chỉ còn `7.6 %` ở cặp `(0.3, 0.8)` có `low lost = 0.9237`).

**Rủi ro khi chuyển sang dữ liệu thật (KITTI / VinFast):** Rủi ro lớn nhất là **giả định một mặt phẳng mặt đường toàn cục duy nhất của RANSAC sẽ phá sản trên địa hình thực tế** có dốc thay đổi liên tục (cầu vượt, hầm chui, ngã tư gồ ghề), bậc vỉa hè (curb) và rung lắc pitch/roll của thân xe — dẫn đến vừa bỏ sót mặt đường ở xa (tạo dày đặc box giả) vừa cắt mất chân người đi bộ và chướng ngại thấp. Bên cạnh đó, DBSCAN dùng `eps` cố định và đóng khung box thẳng trục (`yaw = 0`) không phân loại sẽ chịu tổn thất lớn khi gặp mật độ điểm giảm nhanh theo cự ly, xe xoay góc bất kỳ (chỉ thấy cạnh chữ L nên box thẳng trục có IoU thấp), vật thể đứng sát nhau bị gộp cụm, và vô số cấu trúc nền như cây cối, biển báo, lan can gây FP tràn lan. Khi triển khai thật cần thay RANSAC phẳng bằng tách mặt đường phân vùng (như Patchwork++) và dùng detector 3D học sâu có dự đoán hướng yaw và phân loại đối tượng.

## Bonus (nếu làm)

Thực hiện **Bonus A**: chấm mô hình depth thật **Depth Anything V2 Small** (bản tương đối `Depth-Anything-V2-Small-hf` trong `src/robot/results/depth_hf.json` và bản metric trong nhà `Depth-Anything-V2-Metric-Indoor-Small-hf` trong `src/robot/results/depth_hf_metric.json`) trên ảnh MuJoCo seed 0, đồng thời chạy `run_all.py tum --predictor hf` trên 8 khung ảnh thật TUM RGB-D (`src/robot/results/tum_hf.csv`, `src/robot/results/tum_hf.json`).

### A1. So sánh Depth Anything V2 (Relative và Metric Indoor) với predictor giả lập trên MuJoCo

| Mô hình / Predictor | Cách căn | AbsRel | RMSE (m) | δ1 | scale | xyz_p95 sau LSQ (m) |
|---|---|---:|---:|---:|---:|---:|
| `noisy` (giả lập metric) | none / median | 0.2000 / 0.0419 | 1.1610 / 0.2994 | 0.4993 / 1.0000 | 1.0000 / 1.2671 | 0.6909 |
| `relative` (giả lập disparity) | median / lsq_disparity | 0.1222 / 0.0397 | 0.8510 / 0.2804 | 0.9434 / 1.0000 | 3.9423 / 0.3297 | 0.6856 |
| `Depth-Anything-V2-Small-hf` (relative) | none | 1.0694 | 13.0732 | 0.0416 | 1.0000 | — |
| `Depth-Anything-V2-Small-hf` (relative) | median | 2.3099 | 34.4841 | 0.2754 | 5.4283 | — |
| `Depth-Anything-V2-Small-hf` (relative) | lsq_depth | 0.7322 | 2.7266 | 0.2227 | 0.0000 | — |
| `Depth-Anything-V2-Small-hf` (relative) | lsq_disparity | 0.0661 | 0.4379 | 0.9979 | 0.0881 | 0.9946 |
| `Depth-Anything-V2-Metric-Indoor-Small-hf` | none | 0.2489 | 1.0621 | 0.4346 | 1.0000 | — |
| `Depth-Anything-V2-Metric-Indoor-Small-hf` | median | 0.1267 | 1.1110 | 0.7056 | 0.7532 | — |
| `Depth-Anything-V2-Metric-Indoor-Small-hf` | lsq_depth | 0.1394 | 0.6602 | 0.8833 | 1.0012 | 1.1020 |
| `Depth-Anything-V2-Metric-Indoor-Small-hf` | lsq_disparity | 0.1625 | 1.2787 | 0.6777 | 1.0978 | — |

**Phân tích khác biệt:**
1. **Bản relative xác nhận mạnh lý thuyết căn disparity ở Câu 2:** Trên mô hình thật `Depth-Anything-V2-Small-hf`, đầu ra disparity có độ dời nền lớn nên `none` (`AbsRel = 1.0694`), `median` (`AbsRel = 2.3099`, `RMSE = 34.48 m`) và `lsq_depth` (`AbsRel = 0.7322`, `scale ≈ 0`) đều hỏng nặng. Chỉ khi căn đúng trong không gian nghịch đảo (`lsq_disparity`, `s = 0.0881`, `t = 0.1187`), AbsRel mới giảm gần 35 lần xuống **`0.0661`**, `RMSE = 0.4379 m`, `δ1 = 0.9979` và `xyz_p95 = 0.9946 m`.
2. **Bản Metric Indoor dùng được trực tiếp ở hàng `none`, nhưng sai hơn bản relative sau khi căn:** Không cần GT (`none`), `Metric-Indoor` đạt `AbsRel = 0.2489` và `RMSE = 1.0621 m` — khả dụng hơn hẳn bản relative thô (`1.0694`), và gần với `noisy` (`none`: `0.2000`). Tuy nhiên nó vẫn ước lượng quá xa khoảng ~33 % (hệ số `median scale = 0.7532`, `lsq_depth shift = -0.8388 m`) và đúng như dự đoán lý thuyết, căn trên disparity (`lsq_disparity`, `AbsRel = 0.1625`) lại tệ hơn `median` (`0.1267`) và `lsq_depth` (`RMSE = 0.6602 m`). Sau khi căn bằng GT, bản relative (`AbsRel = 0.0661`, `xyz_p95 = 0.9946 m`) vượt bản Metric Indoor (`AbsRel = 0.1267–0.1394`, `xyz_p95 = 1.1020 m`) vì đầu metric bị gắn chặt với phân bố tiêu cự/quy mô phòng trong tập huấn luyện ảnh thật, nên dễ méo thang đo khi gặp cảnh tổng hợp lệch miền.
3. **So với predictor giả lập và giới hạn đánh giá:** Cả hai mô hình thật đều có sai số lớn hơn `noisy`/`relative` giả lập (`AbsRel ≈ 0.04`, `xyz_p95 ≈ 0.69 m`) vì: (a) ảnh render MuJoCo là các khối hình học màu phẳng, không có kết cấu thực tế nên đây **không phải đánh giá công bằng** cho mô hình học sâu huấn luyện trên ảnh tự nhiên; (b) mô hình thật có sai số cấu trúc tương quan theo vùng cảnh thay vì nhiễu Gaussian 5 % độc lập từng pixel.

### A2. Ảnh RGB-D thật TUM (`tum --predictor hf`): Depth Anything V2 căn thưa vs nội suy thuần

| Phương pháp trên TUM (8 khung) | 1 % (AbsRel / RMSE / δ1 / xyz_p95) | 5 % (AbsRel / RMSE / δ1 / xyz_p95) | 10 % (AbsRel / RMSE / δ1 / xyz_p95) |
|---|---|---|---|
| `nearest` | 0.0281 / 0.1455 / 0.9790 / 0.1416 m | 0.0126 / 0.0917 / 0.9918 / 0.0537 m | 0.0088 / 0.0718 / 0.9949 / 0.0329 m |
| `linear` | 0.0302 / 0.1268 / 0.9726 / 0.2621 m | 0.0146 / 0.0811 / 0.9897 / 0.1179 m | 0.0102 / 0.0639 / 0.9937 / 0.0718 m |
| `hf_sparse_aligned` | 0.0399 / 0.1328 / 0.9838 / 0.2806 m | 0.0399 / 0.1336 / 0.9826 / 0.2826 m | 0.0399 / 0.1346 / 0.9820 / 0.2868 m |

**Nhận xét:** Ở mật độ thưa nhất **1 %**, `hf_sparse_aligned` đạt `δ1 = 0.9838` cao nhất trong cả ba phương pháp và có RMSE (`0.1328 m`) tốt hơn `nearest` (`0.1455 m`), cho thấy mô hình học sâu tái tạo hình học toàn cục khá tốt trên ảnh thật khi điểm đo ít. Tuy nhiên khi tăng mật độ lên **5 %** và **10 %**, trong khi `nearest` và `linear` cải thiện mạnh (`nearest` giảm `xyz_p95` từ `0.1416 m` xuống `0.0329 m`), thì `hf_sparse_aligned` **bão hòa hoàn toàn** (`AbsRel` đứng yên ở `0.0399`, `xyz_p95 ≈ 0.281–0.287 m`). Nguyên nhân là bước căn `fit_scale_shift` chỉ hiệu chỉnh 2 tham số toàn cục `(s, t)` — chỉ 1 % điểm đã đủ khóa chặt `(s, t)` nên thêm điểm không thể sửa được sai số hình học cục bộ nội tại của mạng nơ-ron. Vì vậy, căn affine toàn cục cho Depth Anything V2 phù hợp khi độ sâu cực thưa hoặc có vùng khuyết lớn (nơi nội suy cục bộ thất bại), còn khi đã có 1–10 % điểm phủ đều thì nội suy bảo toàn biên hoặc mạng depth-completion kết hợp trực tiếp điểm đo cục bộ sẽ cho `xyz_p95` an toàn hơn nhiều.

## Dùng AI

Có sử dụng trợ lý AI trong phạm vi hỗ trợ học tập và kiểm lỗi: rà soát yêu cầu đề bài và rubric, đối chiếu công thức hình học camera/metric/RANSAC cho TODO 1–9, kiểm tra logic xử lý ngoại lệ và biên dữ liệu, hỗ trợ chạy thực nghiệm phần bắt buộc và Bonus A (Depth Anything V2), phân tích đánh đổi số liệu và soát lỗi định dạng báo cáo. Toàn bộ mã nguồn trong `src/robot/perc3d/` đã được kiểm tra từng hàm, chạy xác minh độc lập bằng `tests/test_todos.py`, `run_all.py all`, 3 lệnh Bonus A và `verify.py --rerun`, với mọi số liệu trong báo cáo lấy trực tiếp từ các tệp kết quả do mã sinh ra.
