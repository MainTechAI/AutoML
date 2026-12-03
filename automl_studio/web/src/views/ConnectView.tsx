import { useState } from "react";
import { connectWith, startDemo } from "../api";
import { optedOut } from "../privacy";
import { Button, ErrorNote, Head } from "../components/ui";

const RELEASES = "https://github.com/MainTechAI/AutoML/releases/latest";
const REPO = "https://github.com/MainTechAI/AutoML";

/** The hosted interface's front door: connect to AutoML Studio on this computer, or try the recorded demo. */
export default function ConnectView({ connected, problem = null }: { connected: () => void; problem?: string | null }) {
  const [link, setLink] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(problem);
  const dnt = optedOut();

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
        Build models you can trust, to predict a category or a number, without writing code. The models train on your own computer:
        this page is only the interface, and your data never leaves your machine.
      </Head>

      <section className="panel stack">
        <h2>Connect to AutoML Studio on this computer</h2>
        <ol className="steps-list">
          <li>
            <strong>Install it once:</strong> the <a href={RELEASES} target="_blank" rel="noreferrer">desktop app</a> for
            Windows, macOS or Linux, or with Python: <code>pip install "automl-studio[studio]"</code>.
          </li>
          <li>
            <strong>Start it for this page:</strong> <code>automl-studio --hosted</code>. It opens this page already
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

      <details className="panel privacy">
        <summary>Privacy: what this website records</summary>
        <div className="stack small">
          <p><strong>Your data never comes here.</strong> Tables, column names, models and results stay on your computer;
            this page only shows what the studio on your computer sends to your browser. The demo is a recording.</p>
          <p><strong>The website counts visits and measures its own speed</strong> with Vercel Web Analytics and Speed
            Insights, so we know whether anyone uses it and whether it loads fast:</p>
          <ul>
            <li>that the page was opened, with the site's bare address only (never the link that connects it to your
              computer, and never where you are in the app);</li>
            <li>the site that linked here, the country, and the kind of device, browser and operating system;</li>
            <li>how fast the page loaded and reacted, and the rough class of your connection (for example “4g”);</li>
            <li>two counts with no details: “demo started” and “studio connected”.</li>
          </ul>
          <p><strong>No cookies, no account, no advertising, nothing sold or shared.</strong> Vercel counts visitors with a
            hash of the request that changes every day and is not kept, and does not store IP addresses
            (<a href="https://vercel.com/docs/analytics/privacy-policy" target="_blank" rel="noreferrer">how Vercel
            describes it</a>). {dnt ? <strong>Your browser asks not to be tracked, so nothing is recorded for your visits.</strong>
              : <>If your browser sends “Do Not Track” or Global Privacy Control, nothing is recorded.</>}</p>
          <p>The app on your computer (desktop or pip) has no statistics of any kind. Feedback is stored only if you send it.</p>
        </div>
      </details>

      <p className="small muted">Open source (GPL-3.0): <a href={REPO} target="_blank" rel="noreferrer">github.com/MainTechAI/AutoML</a>.
        Benchmarked on 55 AutoML Benchmark tasks: second of 14 systems at a 5-minute budget.</p>
    </div>
  );
}
