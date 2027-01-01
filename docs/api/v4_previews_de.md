# Vertrag: Bilder in der Größe des Bildschirms

Erkennbar an `preview_edge` in `api_features`. Ohne die neuen Angaben antwortet jede Route wie bisher.

`edge` ist die **längste Kante** in Pixeln. Es gibt vier Stufen: **480, 960, 1600, 2400**. Jeder Wunsch wird auf die nächste
Stufe aufgerundet, größere auf 2400. Vergrößert wird nie. Sinnvoll: angezeigte Kante mal `devicePixelRatio`. Ein Wert, der
keine ganze Zahl ab 1 ist, ergibt 400 `BAD_REQUEST`.

| Bild | Anfrage |
|---|---|
| Ergebnis, Vergleich, Artefakte | `GET /api/runs/<id>/image-preview?path=<pfad>&edge=960`; mit `edge` auch für `.png` und `.jpg` |
| HMS-Vorschau | `POST /api/runs/<id>/hme-preview` mit `"edge": 960` im Körper |
| BGE-Vorschau | `POST /api/runs/<id>/bge-preview` mit `"edge": 960`; `view: diagnostics` bleibt JSON |
| Live-Editor | `GET /api/pi/live-image-chat/image?session_id=<id>&edge=960` |

**Antwort:** `image/jpeg` mit `ETag`, `Cache-Control: private, no-cache` und dem Kopf
`X-Preview: {"width":960,"height":640,"full_width":6000,"full_height":4000}`, bei HMS dazu `diagnostics`.

- Der Browser behält `GET`-Bilder selbst und fragt nur nach, ob sie noch gelten: 304 ohne Inhalt. Einfach die Adresse in
  `<img src>` setzen.
- Bei den beiden `POST` hält die Seite das Bild selbst. Mit `If-None-Match: <etag>` kommt auch dort 304.
- BGE und HMS rechnen wie bisher auf höchstens 1600 Pixeln; eine größere Stufe bringt dort nichts.
- Helligkeit und Kontrast sind in jeder Stufe gleich.
- `GET /api/runs/<id>/artifacts/raw/<pfad>` trägt ebenfalls `ETag` und antwortet mit 304.

**Live-Editor:** Alle `POST`, die ein Bild zurückgeben, nehmen `"edge"` (Bild in der Antwort kleiner) und `"image": false`
(kein Bild in der Antwort). Mit einer der beiden Angaben enthält die Antwort `image_version`. Sie ändert sich mit jedem
Schritt und ist nach einem Rückgängig wieder die alte. Empfohlen fürs Telefon: `"image": false` senden und danach
`/image?…&edge=…&v=<image_version>` laden; nach einem Rückgängig kommt dann nur ein 304. `image_width` und `image_height`
meinen immer das ganze Bild.

**Ablage:** 64 MB im Speicher, 512 MB in `<runtime>/preview_cache`, das am längsten Unbenutzte geht zuerst. Andere Grenze mit
`TILE_COMPILE_PREVIEW_CACHE_MB`, `0` nur im Speicher. Nichts davon liegt im Laufordner, und beim Löschen eines Laufs gehen
seine Bilder mit. Bilder des Live-Editors bleiben nur im Speicher.
