"""Local input tests. Cases go through the same decoding and inference as uploads."""
from io import BytesIO
from PIL import Image, ImageFilter, ImageEnhance
from eyewear import DATA, ROOT


def cases():
    plain = Image.open(DATA/'test/no_eyewear/188.png').convert('RGB')
    glasses = Image.open(DATA/'test/safety_glasses/24.png').convert('RGB')
    regular = Image.open(ROOT/'images/regular/test/202.jpg').convert('RGB')
    pair = Image.new('RGB',(640,320))
    pair.paste(plain.resize((320,320)))
    pair.paste(glasses.resize((320,320)),(320,0))
    yield 'Safety glasses',glasses,'safety_glasses'
    yield 'No glasses',plain,'no_eyewear'
    yield 'Ordinary glasses',regular,'regular_glasses'
    yield 'No glasses · difficult example',Image.open(DATA/'test/no_eyewear/89.png'),'no_eyewear'
    yield 'Safety glasses · difficult example',Image.open(DATA/'test/safety_glasses/214.png'),'safety_glasses'
    yield 'Multiple faces',pair,'review'
    yield 'Blank image',Image.new('RGB',(320,320),'gray'),'review'
    yield 'Dark scene',ImageEnhance.Brightness(plain).enhance(.08),'review'
    yield 'Overexposed',Image.new('RGB',(320,320),'white'),'review'
    yield 'Heavy blur',plain.filter(ImageFilter.GaussianBlur(18)),'review'
    yield 'Low resolution',plain.resize((28,28)),'review'
    yield 'Empty upload',b'','review'
    yield 'Corrupt photo',b'\xff\xd8\xff\xe0broken','review'
    yield 'Unsupported file',b'%PDF-1.7','review'
    yield 'Over 8 MB',bytes(8388609),'review'


def run_checks(analyze):
    rows=[]
    for name, image, expected in cases():
        if isinstance(image,Image.Image):
            stream=BytesIO()
            image.save(stream,format='PNG')
            image=stream.getvalue()
        result=analyze(image)
        rows.append(dict(name=name,expected=expected,**result))
    return rows
