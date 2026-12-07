export const isSnapshot = import.meta.env.VITE_RECORDED === "1";
export function route() {
  return isSnapshot
    ? new URL(location.hash.slice(1) || "/", location.origin)
    : new URL(location.href);
}
export function href(path: string) {
  return isSnapshot ? "#" + path : path;
}
export function reportUrl(format: string) {
  return isSnapshot
    ? import.meta.env.BASE_URL + "evaluation." + format
    : "/api/reports/download?format=" + format;
}
