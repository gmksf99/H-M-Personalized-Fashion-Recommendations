"""상품 종류별 옷 그림(SVG). 상품 사진 대신 형태만 보여주고, 색상 이름에 맞춘 대략의 색을 입힌다."""
from urllib.parse import quote

COLORS = {
    "Black": "#2a2a2a", "White": "#ffffff", "Off White": "#f6f1e4", "Grey": "#8f8f8f", "Beige": "#d8c3a0",
    "Greyish Beige": "#b9ab97", "Blue": "#3d72c4", "Turquoise": "#36b3ab", "Green": "#4a9a55", "Greenish Khaki": "#78794f",
    "Yellow": "#f0cd3c", "Orange": "#ee8a35", "Red": "#cf2f35", "Pink": "#ea86ad", "Purple": "#8a5fb5",
    "Yellowish Brown": "#99693a", "Gold": "#c9a545", "Silver": "#c3c7cb", "Bronze/Copper": "#a96f42",
}

LONG = "M36 16L21 24L11 74L22 77L31 44V86H69V44L78 77L89 74L79 24L64 16Q50 27 36 16Z"
CUFFS = "M12 69L23 72M88 69L77 72M31 80H69"
# 형태: (색을 채울 모양, 그 위에 그을 선)
SHAPES = {
    "tee": ("M35 18L15 30L23 47L32 42V84H68V42L77 47L85 30L65 18Q50 30 35 18Z", "M32 79H68M37 21Q50 34 63 21"),
    "tank": ("M37 14V28Q36 38 30 42V86H70V42Q64 38 63 28V14H57Q57 32 50 32Q43 32 43 14Z", "M30 81H70"),
    "sweater": (LONG, CUFFS + "M38 19Q50 32 62 19M42 42V74M50 38V74M58 42V74"),
    "shirt": (LONG, "M36 16L45 30L50 22L55 30L64 16M50 24V86M53 38H54M53 50H54M53 62H54M53 74H54"),
    "cardigan": (LONG, CUFFS + "M37 17L50 46L63 17M50 46V86M53 54H54M53 64H54M53 74H54"),
    "jacket": (LONG, "M36 16L40 36L50 52L60 36L64 16M50 52V86M36 64H44M56 64H64"),
    "hoodie": (LONG + "M36 16Q36 5 50 5Q64 5 64 16Q50 30 36 16Z", CUFFS + "M46 24V38M54 24V38M39 72L43 58H57L61 72Z"),
    "coat": ("M36 10L22 18L13 68L24 71L31 42L28 93H72L69 42L76 71L87 68L78 18L64 10Q50 20 36 10Z",
             "M36 10L41 32L50 44L59 32L64 10M50 44V93M35 62H43M57 62H65"),
    "trousers": ("M33 12H67L73 90H55L50 38L45 90H27Z", "M32 19H68M50 19V38M36 19Q37 28 33 30M64 19Q63 28 67 30"),
    "leggings": ("M36 10H64L64 50L60 90H52L50 38L48 90H40L36 50Z", "M36 16H64"),
    "shorts": ("M31 26H69L76 70H53L50 50L47 70H24Z", "M30 33H70M50 33V50"),
    "skirt": ("M37 20H63L78 82H22Z", "M36 27H64M44 27L38 82M56 27L62 82"),
    "dress": ("M39 12L35 26Q36 36 40 44L24 88H76L60 44Q64 36 65 26L61 12H57Q56 24 50 24Q44 24 43 12Z", "M40 44H60M46 44L41 88M54 44L59 88"),
    "jumpsuit": ("M38 12L33 28L37 46L30 90H47L50 58L53 90H70L63 46L67 28L62 12H57Q56 24 50 24Q44 24 43 12Z", "M37 46H63M50 46V58"),
    "bra": ("M18 46Q20 66 36 66Q46 66 50 57Q54 66 64 66Q80 66 82 46Q70 46 66 36Q62 48 50 52Q38 48 34 36Q30 46 18 46Z", "M34 36L31 18M66 36L69 18"),
    "briefs": ("M20 36H80L77 49Q60 53 56 72H44Q40 53 23 49Z", "M20 41H79"),
    "swimsuit": ("M37 12V30Q32 42 36 52Q32 62 29 68Q42 70 46 86H54Q58 70 71 68Q68 62 64 52Q68 42 63 30V12H59Q58 34 50 34Q42 34 41 12Z", ""),
    "socks": ("M40 12H62V52Q62 58 56 63L38 82Q30 90 22 82Q16 75 24 68L40 54Z", "M40 20H62M24 68Q34 72 38 82"),
    "boots": ("M34 12H58V56Q76 60 82 72V84H34Z", "M34 77H82M34 20H58"),
    "shoe": ("M14 44Q24 50 34 38L52 53Q66 61 82 63Q90 67 87 78H14Z", "M14 71H88M40 50L46 45M47 56L53 51"),
    "heels": ("M16 34Q24 37 32 49Q46 66 72 68Q86 70 88 78H60Q42 76 28 60L24 84H19Z", ""),
    "sandal": ("M10 68Q40 60 90 68V77H10ZM52 64Q58 40 74 64H67Q60 50 58 64ZM20 65Q20 42 34 42Q44 44 44 63H38Q38 50 32 49Q26 50 26 64Z", ""),
    "bag": ("M20 42H80L85 86H15Z", "M36 50V34Q36 16 50 16Q64 16 64 34V50"),
    "hat": ("M25 58Q25 24 50 24Q75 24 75 58ZM14 58H86V67H14Z", "M50 24V20"),
    "scarf": ("M28 18Q50 32 72 18L76 32Q66 40 60 40V88H42V41Q32 40 24 32Z", "M42 41Q52 44 60 40M42 80H60"),
    "belt": ("M8 43H92V57H8Z", "M30 38H46V62H30ZM38 50H52M60 50H61M68 50H69M76 50H77"),
    "jewelry": ("M30 34A16 16 0 1 0 31 34ZM30 41A9 9 0 1 1 29 41ZM70 34A16 16 0 1 0 71 34ZM70 41A9 9 0 1 1 69 41Z", "M30 34V22M70 34V22"),
    "glasses": ("M12 42H44V52Q44 66 28 66Q12 66 12 52ZM56 42H88V52Q88 66 72 66Q56 66 56 52Z", "M44 47Q50 42 56 47"),
    "gloves": ("M34 86V56L22 44Q20 36 28 38L36 46V22Q40 14 44 22V40V16Q48 9 52 16V40V19Q56 12 60 19V42V27Q64 21 67 28V60L62 86Z", "M34 77H64"),
    "tag": ("M22 52L50 24H78V52L50 80ZM67 31A4 4 0 1 0 68 31Z", "M71 35Q84 26 88 14"),
}
# 상품 종류 -> 형태. 여기 없는 종류는 가격표 모양(tag)으로 보여준다
KINDS = {
    "tee": ["T-shirt", "Top", "Polo shirt", "Pyjama set", "Garment Set", "Kids Underwear top", "Underwear set"],
    "tank": ["Vest top", "Outdoor Waistcoat", "Tailored Waistcoat", "Swimwear top"],
    "sweater": ["Sweater"], "cardigan": ["Cardigan"], "hoodie": ["Hoodie"], "shirt": ["Shirt", "Blouse"],
    "jacket": ["Jacket", "Blazer"], "coat": ["Coat", "Robe"],
    "trousers": ["Trousers", "Outdoor trousers", "Pyjama bottom", "Long John"],
    "leggings": ["Leggings/Tights", "Underwear Tights"], "shorts": ["Shorts"], "skirt": ["Skirt", "Sarong"],
    "dress": ["Dress", "Night gown", "Underdress", "Costumes"],
    "jumpsuit": ["Jumpsuit/Playsuit", "Dungarees", "Pyjama jumpsuit/playsuit", "Outdoor overall"],
    "bra": ["Bra", "Bikini top", "Swimwear set"], "briefs": ["Underwear bottom", "Swimwear bottom"],
    "swimsuit": ["Swimsuit", "Bodysuit", "Underwear body", "Underwear corset"], "socks": ["Socks", "Leg warmers"],
    "boots": ["Boots", "Bootie"],
    "shoe": ["Sneakers", "Other shoe", "Flat shoe", "Flat shoes", "Ballerinas", "Slippers", "Moccasins"],
    "heels": ["Heels", "Pumps", "Wedge"], "sandal": ["Sandals", "Heeled sandals", "Flip flop"],
    "bag": ["Bag", "Weekend/Gym bag", "Backpack", "Cross-body bag", "Tote bag", "Shoulder bag", "Wallet"],
    "hat": ["Hat/beanie", "Cap/peaked", "Hat/brim", "Beanie", "Cap", "Felt hat", "Straw hat", "Bucket hat"],
    "scarf": ["Scarf"], "belt": ["Belt"], "jewelry": ["Earring", "Earrings", "Necklace", "Ring", "Bracelet"],
    "glasses": ["Sunglasses", "Eyeglasses"], "gloves": ["Gloves"],
}
SHAPE_OF = {kind: shape for shape, kinds in KINDS.items() for kind in kinds}


def color_of(name):
    """색상 이름을 화면 색으로 바꾼다. 투명, 알 수 없음 등은 None."""
    if name in COLORS:
        return COLORS[name]
    tone, _, base = name.partition(" ")
    if base not in COLORS:
        return None
    target = {"Light": "white", "Dark": "black"}.get(tone)
    return f"color-mix(in srgb, {COLORS[base]} 55%, {target})" if target else COLORS[base]


def draw(kind, color_name):
    """상품 종류와 색상에 맞는 옷 그림. 색을 모르면 점선 테두리로 구분한다.

    Streamlit이 화면에 직접 넣은 SVG를 지우므로 img 태그에 담는다.
    """
    fill, lines = SHAPES[SHAPE_OF.get(kind, "tag")]
    color = color_of(color_name)
    dark = color_name in ("Black", "Dark Blue", "Dark Grey", "Dark Green", "Dark Red", "Dark Purple")
    dash = "" if color else ' stroke-dasharray="3 2"'
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" fill="none" stroke-linejoin="round" stroke-linecap="round">'
        f'<path d="{fill}" fill-rule="evenodd" style="fill:{color or "#f3f3f3"}" stroke="#4a4a4a" stroke-width="1"{dash}/>'
        f'<path d="{lines}" stroke="{"#a8a8a8" if dark else "#4a4a4a"}" stroke-width="1"/></svg>'
    )
    return f'<img alt="" src="data:image/svg+xml,{quote(svg)}">'
