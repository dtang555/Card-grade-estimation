import { useEffect, useId, useRef, useState } from "react";

export default function UploadSlot({ side, file, onChange }) {
  const id = useId();
  const inputRef = useRef(null);
  const [preview, setPreview] = useState(null);
  const [dragging, setDragging] = useState(false);

  useEffect(() => {
    if (!file) {
      setPreview(null);
      if (inputRef.current) inputRef.current.value = "";
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function handleDrop(e) {
    e.preventDefault();
    setDragging(false);
    const dropped = e.dataTransfer.files?.[0];
    if (dropped && dropped.type.startsWith("image/")) onChange(dropped);
  }

  return (
    <div className="slot">
      <label
        htmlFor={id}
        className={`slot-frame${dragging ? " is-dragging" : ""}${preview ? " has-image" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
      >
        {preview ? (
          <img src={preview} alt={`${side} of the card`} />
        ) : (
          <span className="slot-empty">
            <span className="slot-side">{side}</span>
            <span className="slot-help">Drop a photo here or choose a file</span>
          </span>
        )}
      </label>
      <input
        ref={inputRef}
        id={id}
        type="file"
        accept="image/*"
        className="visually-hidden"
        onChange={(e) => onChange(e.target.files?.[0] ?? null)}
      />
      <div className="slot-caption">
        <span>{side}</span>
        {file && (
          <button className="link" onClick={() => onChange(null)}>
            Remove
          </button>
        )}
      </div>
    </div>
  );
}
