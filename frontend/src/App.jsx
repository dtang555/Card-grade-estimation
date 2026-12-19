import { useEffect, useState } from "react";
import UploadSlot from "./UploadSlot.jsx";
import Result from "./Result.jsx";

const MAX_BYTES = 10 * 1024 * 1024;

export default function App() {
  const [front, setFront] = useState(null);
  const [back, setBack] = useState(null);
  const [status, setStatus] = useState("idle"); // idle | loading | done | error
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  // A new photo makes the old result stale.
  useEffect(() => {
    setResult(null);
    if (status === "done") setStatus("idle");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [front, back]);

  function pick(setter) {
    return (file) => {
      setError("");
      if (file && file.size > MAX_BYTES) {
        setError(`${file.name} is larger than 10 MB. Use a smaller photo.`);
        return;
      }
      setter(file);
    };
  }

  async function estimate() {
    setStatus("loading");
    setError("");
    const body = new FormData();
    body.append("front", front);
    body.append("back", back);
    try {
      const res = await fetch("/api/predict", { method: "POST", body });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || `The server returned an error (${res.status}).`);
      setResult(data);
      setStatus("done");
    } catch (err) {
      setError(
        err instanceof TypeError
          ? "Couldn't reach the server. Check your connection and try again."
          : err.message
      );
      setStatus("error");
    }
  }

  function reset() {
    setFront(null);
    setBack(null);
    setResult(null);
    setError("");
    setStatus("idle");
  }

  const ready = front && back && status !== "loading";

  return (
    <div className="page">
      <header className="masthead">
        <h1>Card Grade Estimator</h1>
        <p className="lede">
          Upload a photo of the front and back of a Pokémon card. A model trained on
          25,000 graded cards estimates the grade it would get, from 1 to 10.
        </p>
      </header>

      <main>
        <section className="uploads" aria-label="Card photos">
          <UploadSlot side="Front" file={front} onChange={pick(setFront)} />
          <UploadSlot side="Back" file={back} onChange={pick(setBack)} />
        </section>

        <div className="actions">
          <button className="primary" disabled={!ready} onClick={estimate}>
            {status === "loading" ? "Estimating…" : "Estimate grade"}
          </button>
          {(front || back) && status !== "loading" && (
            <button className="quiet" onClick={reset}>
              Start over
            </button>
          )}
          {!front || !back ? (
            <span className="hint">Add both sides to continue.</span>
          ) : null}
        </div>

        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}

        {status === "loading" && (
          <p className="hint" aria-live="polite">
            Cropping the card and running the model. The first request after the app
            wakes up can take up to a minute.
          </p>
        )}

        {result && <Result result={result} />}
      </main>

      <footer className="footnote">
        <p>
          An estimate from a machine learning model, not an official grade. Not affiliated
          with any grading company. Your photos are processed in memory and not stored.
        </p>
        <p>
          <a href="https://github.com/dtang555/Card-grade-estimation">Source code and results</a>
        </p>
      </footer>
    </div>
  );
}
