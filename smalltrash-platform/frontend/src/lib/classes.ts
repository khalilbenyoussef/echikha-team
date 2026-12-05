/** Model classes (keys exactly as the YOLO model names them, incl. the dataset's "Cardboar" typo). */
export const CLASSES = ["Plastic", "Glass", "Metal", "Fabrics", "Cardboar", "Wood", "Other"] as const;

export const CLASS_COLORS: Record<string, string> = {
  Plastic: "#ef4444",
  Glass: "#06b6d4",
  Metal: "#64748b",
  Fabrics: "#d946ef",
  Cardboar: "#f59e0b",
  Wood: "#92400e",
  Other: "#8b5cf6",
};

export const CLASS_LABELS: Record<string, string> = { Cardboar: "Cardboard" };

export const classColor = (c: string) => CLASS_COLORS[c] ?? "#334155";
export const classLabel = (c: string) => CLASS_LABELS[c] ?? c;
