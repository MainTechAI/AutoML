/** The visitor's browser asks sites not to track (Do Not Track or Global Privacy Control): no statistics then. */
export function optedOut(): boolean {
  const n = navigator as Navigator & { globalPrivacyControl?: boolean; msDoNotTrack?: string };
  const dnt = n.doNotTrack ?? n.msDoNotTrack ?? (window as Window & { doNotTrack?: string }).doNotTrack;
  return n.globalPrivacyControl === true || dnt === "1" || dnt === "yes";
}
