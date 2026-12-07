import { animate, useReducedMotion } from "framer-motion";
import { useEffect, useState } from "react";
export default function MeasuredCount({
  value,
  pad = false,
}: {
  value: number;
  pad?: boolean;
}) {
  const reduced = useReducedMotion(),
    [display, setDisplay] = useState(value);
  useEffect(() => {
    if (reduced) {
      setDisplay(value);
      return;
    }
    const animation = animate(0, value, {
      duration: 0.4,
      ease: "easeOut",
      onUpdate: (n) => setDisplay(Math.round(n)),
    });
    return () => animation.stop();
  }, [value, reduced]);
  return (
    <span aria-label={String(value)}>
      {String(display).padStart(pad ? 2 : 1, "0")}
    </span>
  );
}
