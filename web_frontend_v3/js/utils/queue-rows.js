// The rows of the filter queue. A field's handler keeps the row it was made for, so the row is changed where it is:
// a copy in its place would be lost to the next keystroke.
export function updateRow(rows, row, changes) {
  Object.assign(row, changes);
  return rows;
}
