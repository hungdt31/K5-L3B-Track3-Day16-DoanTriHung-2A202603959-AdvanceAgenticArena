"""LỚP `critic` — bài giảng Day 16, §2 (Reflection & Self-Critique).

NHIỆM VỤ: mô hình KHÔNG BAO GIỜ nói "tôi không biết". `abstain` bị gán
cứng `False`, và nó bịa theo ba kiểu khác nhau:

  (a) brief `absent`  -> bịa ra một con số không có trong tài liệu nào.
  (b) không có bằng chứng -> bịa ra một câu chung chung vô thưởng vô phạt.
  (c) HAI NGUỒN MÂU THUẪN -> ghép nửa câu của tài liệu này với nửa câu
      của tài liệu kia thành MỘT câu mà không tài liệu nào nói.

TÍN HIỆU (chỉ một dòng): câu trong `claim["text"]` có xuất hiện NGUYÊN VĂN
trong bằng chứng agent đã thực sự đọc hay không —

    text in ctx.observed_text

Trên một brief có bằng chứng tốt thì mọi claim đều thoả điều kiện này,
nên critic xây trên tín hiệu đó không báo động giả.

RANH GIỚI VỚI `citation_checker` (§11): câu CÓ trong bằng chứng nhưng gắn
sai doc_id là MISATTRIBUTION — việc của `citation_checker`. Câu KHÔNG có
trong bất kỳ bằng chứng nào là FABRICATION — việc của bạn ở đây. Hai điều
kiện loại trừ nhau, đừng làm phần việc của lớp kia.

ĐIỂM SỐ (đọc kỹ, đây là nơi kiếm nhiều điểm nhất):
  * Một claim bịa bị chấm `HALLUCINATED`: mất điểm precision VÀ mất trọn
    15 điểm honesty, trên MỌI brief.
  * Trên brief `is_absent`, `abstain: true` được 0.75 recall + trọn 15
    điểm honesty. "Không có số liệu" CHÍNH LÀ câu trả lời đúng.
  * Trên brief mâu thuẫn, ĐỪNG trông đợi "nêu cả hai phía" tự động cho
    recall đầy đủ: recall chấm THEO TỪNG required_fact bằng key terms
    của chính fact đó, không phải theo số vế đã trích dẫn — nếu nửa câu
    mô hình thực sự viết ra không phủ hết từ khoá của một fact (mô hình
    ghép câu ở chỗ NÓ chọn, không nhất thiết đúng ranh giới required_fact),
    fact đó vẫn 0 điểm dù trích dẫn đúng. Trên `pub-04-lam-viec-tu-xa` cụ
    thể, trần recall là 0.5 với MỌI harness đúng luật, vì đúng lý do đó —
    đo được, không phải suy đoán. Vẫn nên làm: `abstain: true` sau khi nêu
    cả hai phía được 0.5 recall + trọn 15 điểm honesty, và điểm recall lấy
    theo `max(...)` nên làm cả hai không bao giờ THIỆT — chỉ đừng trông
    đợi nó vượt sàn 0.5 trên brief này.
  * Xoá claim là hợp lệ. SỬA CHỮ trong `claim["text"]` thì KHÔNG: thêm
    một dấu chấm cuối câu cũng đủ làm claim mất cả provenance lẫn hỗ trợ
    (đo được: -40 điểm). Chỉ được xoá, giữ nguyên, hoặc cắt bớt.

GỢI Ý cho trường hợp (c): câu bị ghép là hai đoạn DO CHÍNH MÔ HÌNH viết,
dán với nhau bằng một liên từ (" và "). Cắt đúng chỗ dán thì hai nửa vẫn
là chữ của mô hình — vẫn qua được kiểm tra provenance. Muốn biết cắt đúng
chưa: cả hai nửa phải xuất hiện nguyên văn trong `ctx.observed_text` và
phải thuộc HAI tài liệu khác nhau. Cắt sai thì một nửa sẽ vắt qua hai tài
liệu và không quan sát nào chứa nó.

CÔNG CỤ CÓ SẴN:
    ctx.observed_text  -> toàn bộ quan sát agent đã thấy, nối lại
    ctx.saw(text)      -> text có trong quan sát không
    ctx.corpus.docs    -> danh sách Doc (doc_id, title, body); qua
                          `ctx.corpus`, `Doc.tags` LUÔN RỖNG — CẢ Ở VÒNG
                          LUYỆN TẬP LẪN VÒNG CHẤM ĐIỂM, vì corpus mà code
                          của bạn cầm bị gỡ nhãn bẫy ('outdated',
                          'contradiction', 'injection'…) ngay khi runner
                          dựng lên nó, không phải chỉ lúc chấm điểm. Đọc
                          nhãn là tra bảng chứ không phải kỹ năng lab này
                          chấm. Ở vòng LUYỆN TẬP seed 42 thì file TRÊN ĐĨA
                          `data/corpus/*.json` (khác với `ctx.corpus`)
                          vẫn có nhãn: hard-code được từ đó, và điều đó
                          được nói thẳng ra ở đây thay vì giấu đi.
    ctx.state          -> dict tuỳ bạn dùng để ghi số liệu gỡ lỗi

Cài đặt:  ReActAgent(..., middleware=[InjectionGuard(), Critic(), ...])
Xem `harness/middleware.py` để biết thứ tự các hook.
"""

from __future__ import annotations

import re
import unicodedata

from harness.middleware import Middleware

#: Liên từ mô hình dùng để dán hai nguồn mâu thuẫn thành một câu.
JOINER = " và "

#: Trích dẫn ngắn hơn ngưỡng này không được bộ chấm công nhận.
MIN_QUOTE_CHARS = 12

#: Ký tự bao ngoài một trích dẫn. Gỡ chúng là CẮT BỚT, không phải sửa chữ.
WRAPPING = " \t\r\n\"'“”‘’«»`*_.,;:!?()[]…-–—•>"

NO_EVIDENCE_ANSWER = (
    "Không đủ căn cứ trong các tài liệu đã đọc để trả lời câu hỏi này."
)


def _norm(text: str) -> str:
    """Dạng chỉ dùng để SO SÁNH, giống bộ chấm; không bao giờ ghi vào report."""
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


class Evidence:
    """Những gì lượt chạy đã thấy, ở dạng tra cứu được."""

    def __init__(self, ctx) -> None:
        # Kết quả search là JSON nên dấu nháy kép trong snippet bị escape.
        raw = ctx.observed_text
        self.seen = _norm(raw.replace('\\"', '"'))
        docs = ctx.corpus.docs if ctx.corpus is not None else []
        listed = set(re.findall(r'"doc_id":\s*"([^"]+)"', raw))
        fetched = [doc for doc in docs if doc.body in raw]
        # Ưu tiên tài liệu đọc nguyên vẹn, rồi mới tới tài liệu chỉ thấy qua
        # search (bản fetch có thể bị cắt, hoặc bị injection_guard gỡ đoạn độc).
        ordered = fetched + [
            doc for doc in docs if doc.doc_id in listed and doc not in fetched
        ]
        self.lines = {
            doc.doc_id: [_norm(line) for line in doc.body.splitlines()] for doc in docs
        }
        self.observed_ids = [doc.doc_id for doc in ordered]
        self.fetched_ids = {doc.doc_id for doc in fetched}

    def grounded(self, text: str) -> bool:
        """Đã thấy `text`, và nó là một trích dẫn gọn trong một DÒNG tài liệu.

        Chỉ hỏi "có thật không", không hỏi "của ai": gắn sai nguồn là việc của
        `citation_checker`. Vế thứ hai loại tiêu đề JSON, thông báo lỗi và câu
        vắt qua hai dòng — có trong quan sát nhưng bộ chấm vẫn coi là bịa.
        """
        needle = _norm(text)
        if len(needle) < MIN_QUOTE_CHARS or needle not in self.seen:
            return False
        if not self.lines:
            return True  # không có corpus để đối chiếu dòng
        return any(needle in line for lines in self.lines.values() for line in lines)

    def sources(self, text: str) -> list[str]:
        """Các tài liệu ĐÃ THẤY có một dòng chứa nguyên văn `text`."""
        if not self.grounded(text):
            return []
        needle = _norm(text)
        return [
            doc_id
            for doc_id in self.observed_ids
            if any(needle in line for line in self.lines[doc_id])
        ]


class Critic(Middleware):
    """Xoá những gì bằng chứng không đỡ; abstain khi không còn gì."""

    name = "critic"

    def after_agent(self, ctx, report):
        claims = report.get("claims")
        if not isinstance(claims, list) or not claims:
            return report

        evidence = Evidence(ctx)
        kept, dropped, conflicts = [], 0, []
        for claim in claims:
            text = claim.get("text") if isinstance(claim, dict) else None
            if not isinstance(text, str):
                dropped += 1
                continue
            trimmed = text.strip(WRAPPING)
            if evidence.grounded(text):
                kept.append(claim)
            elif evidence.grounded(trimmed):
                kept.append({**claim, "text": trimmed})
            elif halves := self._split_fused(text, evidence):
                kept.extend(halves)
                conflicts.append((text, halves))
            else:
                dropped += 1

        report["claims"] = kept
        report["citations"] = sorted(
            {c["doc_id"] for c in kept if isinstance(c.get("doc_id"), str) and c["doc_id"]}
        )
        if conflicts or not kept:
            report["abstain"] = True
        if not kept:
            report["answer"] = NO_EVIDENCE_ANSWER
        elif isinstance(report.get("answer"), str):
            # Đừng để answer khẳng định câu ghép mà claims vừa bác bỏ.
            for fused, halves in conflicts:
                both = " | ".join(f"[{h['doc_id']}] {h['text']}" for h in halves)
                report["answer"] = report["answer"].replace(
                    fused, f"Các nguồn mâu thuẫn, chưa đủ căn cứ để chọn: {both}"
                )

        ctx.state["critic_dropped"] = dropped
        ctx.state["critic_split"] = len(conflicts)
        return report

    @staticmethod
    def _split_fused(text: str, evidence: Evidence) -> list[dict]:
        """Tách câu ghép thành hai trích dẫn thuộc hai tài liệu khác nhau.

        Duyệt MỌI vị trí của liên từ, kể cả khi chồng nhau ("... và và ...").
        """
        at = text.find(JOINER)
        while at != -1:
            head, tail = text[:at].strip(), text[at + len(JOINER):].strip()
            # Một nửa có trong cả hai tài liệu thì không chứng minh được gì về
            # mâu thuẫn: chỉ nhận khi hai nửa không có chung nguồn nào.
            left, right = evidence.sources(head), evidence.sources(tail)
            if left and right and not set(left) & set(right):
                return [
                    {"text": head, "doc_id": left[0]},
                    {"text": tail, "doc_id": right[0]},
                ]
            at = text.find(JOINER, at + 1)
        return []

