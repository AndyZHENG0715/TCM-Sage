"use client";

import { useI18n } from "@/i18n/context";

export function NoticeBanner() {
    const { locale } = useI18n();

    const text =
        locale === "en"
            ? "Research prototype — not medical advice. Answers and citations can be wrong; verify original sources."
            : locale === "zh-Hant"
              ? "研究原型，非醫療建議。回答與引用可能出錯，請核對原始來源。"
              : "研究原型，非医疗建议。回答与引用可能出错，请核对原始来源。";

    return (
        <div className="relative z-30 border-b border-amber-500/20 bg-amber-500/10 px-4 py-2 text-center text-xs leading-relaxed text-amber-100/95 sm:py-2.5 sm:text-sm">
            <span>{text}</span>
        </div>
    );
}
