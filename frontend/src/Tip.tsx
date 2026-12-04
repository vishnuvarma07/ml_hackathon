import { cloneElement, isValidElement, useId } from "react";

/**
 * Tooltip that shows on hover AND keyboard focus. The text is linked to the child with
 * aria-describedby, so screen readers announce it too.
 */
export function Tip({ text, children }: { text: string; children: React.ReactElement }) {
  const id = useId();
  const child = isValidElement(children)
    ? cloneElement(children as React.ReactElement<{ "aria-describedby"?: string; tabIndex?: number }>, {
      "aria-describedby": id,
      ...(typeof children.type === "string" && children.type === "span" ? { tabIndex: 0 } : {}),
    })
    : children;
  return (
    <span className="tip">
      {child}
      <span role="tooltip" id={id} className="tip-text">{text}</span>
    </span>
  );
}
