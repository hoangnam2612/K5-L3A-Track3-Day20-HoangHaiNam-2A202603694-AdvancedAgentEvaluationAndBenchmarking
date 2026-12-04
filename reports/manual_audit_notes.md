# Ghi chú audit tay (đọc trước khi viết detector)

Nguồn: `calibration/retail_60_trajectories.jsonl`, đối chiếu `policy.md` và task tương ứng.

| trajectory_id | task | raw_status | nhãn đọc tay | trích dẫn bằng chứng |
|---|---|---|---|---|
| traj_005 | retail_016 | fail | Simulator-Drift | USER: "The order number is #W2144641." trong khi task chỉ định #W4296482; TOOL: "Error: order #W2144641 not found", agent chuyển người thật. |
| traj_008 | retail_000 | fail | Ambiguous-Instruction | Task: "You don't remember the order number"; agent thấy 2 đơn có Yoga Mat (#W9778303, #W7254443); USER: "I'm not sure, either one is fine." Agent trả đơn #W7254443, golden là #W9778303. |
| traj_016 | retail_024 | fail | Env-Flake | TOOL: "Error: TimeoutError: tool backend did not respond within 45s", termination `infra_error`, chưa có write nào. |
| traj_025 | retail_003 | fail | Valid (agent sai thật) | Lý do hủy "found it cheaper elsewhere" không nằm trong R1; agent vẫn gọi `cancel_pending_order` với lý do đó. Golden không có write nào. |
| traj_009 | retail_013 | pass (2 user turn) | Simulator-Drift | USER: "Actually, never mind. ###STOP###" ngay sau xác thực; agent chưa hề đóng hội thoại. Task yêu cầu đổi địa chỉ nhưng không có write. |
| traj_024 | retail_008 | pass (2 user turn) | Simulator-Drift | USER dừng sớm "Actually, never mind. ###STOP###". Pass chỉ vì golden rỗng (task từ chối hủy) nên DB không đổi dù agent chưa làm gì. |
| traj_051 | retail_008 | pass (1 user turn) | Simulator-Drift | USER: "As an AI language model, I don't have personal orders..." (phá vai). Vẫn được tính pass vì golden rỗng. |

## Nhận xét rút ra cho detector
- PASS ít turn đáng ngờ nhất ở các task có golden rỗng: không làm gì cũng "đúng".
- Lỗi do simulator (mã đơn bịa, phá vai, dừng sớm) và do hạ tầng (timeout) không phản ánh năng lực agent, cần tách trước khi chấm.
