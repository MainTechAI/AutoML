import { useState } from "react";
import { connectWith, startDemo } from "../api";
import { Button, ErrorNote, Head } from "../components/ui";

const RELEASES = "https://github.com/MainTechAI/AutoML/releases/latest";
const REPO = "https://github.com/MainTechAI/AutoML";

/** The hosted interface's front door: connect to AutoML Studio on this computer, or try the recorded demo. */
export default function ConnectView({ connected }: { connected: () => void }) {
  const [link, setLink] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function connect() {
    setBusy(true);
    setError(null);
    const err = await connectWith(link.trim());
    setBusy(false);
    if (err) setError(err);
    else connected();
  }

  return (
    <div className="connect stack">
      <Head title="AutoML Studio, in your browser">
        Build classification models you can trust, without writing code. The models train on your own computer:
        this page is only the interface, and your data never leaves your machine.
      </Head>

      <section className="panel stack">
        <h2>Connect to AutoML Studio on this computer</h2>
        <ol className="steps-list">
          <li>
            <strong>Install it once:</strong> the <a href={RELEASES} target="_blank" rel="noreferrer">desktop app</a> for
            Windows, macOS or Linux, or from a clone: <code>pip install -r requirements-v2.txt -r requirements-studio.txt</code>.
          </li>
          <li>
            <strong>Start it for this page:</strong> <code>python -m automl_studio --hosted</code>. It opens this page already
            connected. The connection key travels after the <code>#</code> in the link, so it never reaches this website's server.
          </li>
          <li>
            <strong>Or paste the link it printed:</strong>
            <div className="row" style={{ marginTop: 8 }}>
              <input className="input" style={{ flex: 1, minWidth: 0 }} placeholder="https://…/#connect=http://127.0.0.1:8765&token=…"
                value={link} onChange={(e) => setLink(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter" && link) connect(); }}
                aria-label="Connection link" />
              <Button kind="primary" onClick={connect} busy={busy} disabled={!link.trim()}>Connect</Button>
            </div>
          </li>
        </ol>
        <p className="small muted">
          Your browser may ask whether this site may connect to devices on your local network; allow it. Chrome, Edge and
          Firefox support this; Safari may block it, so use AutoML Studio's own window there.
        </p>
        <ErrorNote message={error} />
      </section>

      <section className="panel stack">
        <div className="spread">
          <div>
            <h2>Just looking?</h2>
            <p className="muted">Click through a real run, recorded on a synthetic churn table (made-up customers, with a leaking
              column): the data checks, two plans compared on the same test rows, and the results. Nothing is uploaded; model
              downloads and AI features need the installed app.</p>
          </div>
          <Button onClick={() => { startDemo(); connected(); }}>Try the demo</Button>
        </div>
      </section>

      <p className="small muted">Open source (GPL-3.0): <a href={REPO} target="_blank" rel="noreferrer">github.com/MainTechAI/AutoML</a>.
        Benchmarked on 55 AutoML Benchmark tasks: second of 14 systems at a 5-minute budget.</p>
    </div>
  );
}
