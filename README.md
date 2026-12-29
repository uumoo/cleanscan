# CleanScan

Turn phone photos of paper pages into a straight, clean PDF.

![A photo of a page, the page outline, the straightened page and the cleaned page](before_after.png)

## What it does

- **Finds the page** in the photo and straightens it, even when it was taken at an angle.
- **Removes shadows** and makes the paper white.
- **Joins several photos** into one PDF, on A4 or at the photo's own shape.
- **Lets you fix it by hand:** move the corners, rotate the page or change the ink strength.
- **Uses no AI model.** It is classic image processing, so it is small and runs on an ordinary laptop.

![The app](app.png)

## Run it

```bash
pip install -r requirements.txt
python -m streamlit run cleanscan.py
```

No photo ready? Switch on **Try it with a sample photo**.

You can also skip the app:

```bash
python cleanscan.py page1.jpg page2.jpg -o notes.pdf
```

## Styles

![Clean colour, black and white, grayscale and original colour](styles.png)

## How it works

1. **Load:** turn the photo the right way up using the phone's own rotation tag.
2. **Find edges:** run Canny edge detection and Otsu thresholding on both brightness and colour strength. Colour helps when white paper lies on a light desk.
3. **Choose the page:** keep four-sided shapes, and pick the one whose paper is lighter or less colourful than its surroundings on all four sides.
4. **Straighten:** a perspective transform maps the four corners to a rectangle.
5. **Remove shadows:** estimate how bright the bare paper is at every point, then divide the image by it.
6. **Save:** set the ink strength and write the pages to a PDF.

## How well does it work?

`make_demo.py` creates photos whose true page corners are known, with random angles, shadows, blur and noise. A page counts as found when its outline overlaps the true one by at least 95%.

| Surface | Pages found | Median overlap |
|---|---|---|
| Dark desk | 50 of 50 | 99.0% |
| Wood | 50 of 50 | 99.2% |
| Patterned cloth | 50 of 50 | 98.6% |
| Light desk | 50 of 50 | 98.9% |

**These are computer-made photos, which are easier than real ones.** Treat the table as a check that the method works, not as real-world accuracy.

## Limits

- All four corners should be visible. Hands or objects over an edge can confuse it.
- Curved pages, such as an open book, are straightened but not flattened.
- White paper on a white surface may need the corners set by hand.
- "Clean colour" is made for text and drawings. Use "Original colour" for photographs.
- It does not read the text, so the PDF is not searchable.
- iPhone HEIC photos must be saved as JPG first.

## Tests

```bash
pip install pytest
python -m pytest
```

To repeat the measurements and redraw the pictures, run `python make_demo.py`.

## Privacy

The app has no code that saves your photos. If it is hosted online, photos are still sent to that server, so run it on your own computer for private documents.

## Licence

MIT. Built by [Uma Datta](https://github.com/uumoo).
