import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";
import App from "./App";

// Site statistics exist only in the hosted build (see analytics.ts). "./App" imports "./api", which has already
// taken the pairing link out of the address bar.
if (__HOSTED__) void import("./analytics").then((a) => a.start());

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
