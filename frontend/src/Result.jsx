// Plain-language names for each grade, so the number has a meaning beside it.
const GRADE_NAMES = {
  1: "Poor",
  2: "Good",
  3: "Very good",
  4: "Very good to excellent",
  5: "Excellent",
  6: "Excellent to mint",
  7: "Near mint",
  8: "Near mint to mint",
  9: "Mint",
  10: "Gem mint",
};

export default function Result({ result }) {
  const {
    grade_raw,
    grade_rounded,
    front_crop,
    back_crop,
    front_cropped,
    back_cropped,
    inference_ms,
  } = result;
  const markerPos = ((grade_raw - 1) / 9) * 100;
  const uncropped = [!front_cropped && "front", !back_cropped && "back"].filter(Boolean);

  return (
    <section className="result" aria-live="polite" aria-label="Estimated grade">
      <div className="label-strip">
        <div className="label-text">
          <span className="label-kicker">Estimated grade</span>
          <span className="label-name">{GRADE_NAMES[grade_rounded]}</span>
        </div>
        <span className="label-grade">{grade_rounded}</span>
      </div>

      <div className="scale" role="img" aria-label={`Model score ${grade_raw.toFixed(2)} on a scale of 1 to 10`}>
        <div className="scale-track">
          <span className="scale-marker" style={{ left: `${markerPos}%` }} />
        </div>
        <ol className="scale-ticks">
          {Array.from({ length: 10 }, (_, i) => (
            <li key={i} className={i + 1 === grade_rounded ? "is-active" : ""}>
              {i + 1}
            </li>
          ))}
        </ol>
        <p className="scale-note">
          Model score {grade_raw.toFixed(2)}. On held-out test cards the model is within one
          grade about 90% of the time.
          {inference_ms != null && ` Graded in ${Math.round(inference_ms)} ms.`}
        </p>
      </div>

      <div className="seen">
        <h2>What the model looked at</h2>
        <p>
          Your photos are cropped to the card before grading. If a crop below cuts off part
          of the card or includes a lot of background, retake the photo straight on against
          a plain surface.
        </p>
        <div className="seen-images">
          <figure>
            <img src={front_crop} alt="Cropped front used for grading" />
            <figcaption>Front</figcaption>
          </figure>
          <figure>
            <img src={back_crop} alt="Cropped back used for grading" />
            <figcaption>Back</figcaption>
          </figure>
        </div>
        {uncropped.length > 0 && (
          <p className="warn">
            No card edge was found on the {uncropped.join(" and ")}, so the whole photo was
            used. The estimate is less reliable when the card fills only part of the photo.
          </p>
        )}
      </div>
    </section>
  );
}
