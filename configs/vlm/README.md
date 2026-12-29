# VLM prompt files

One line per land-cover class, in the dataset's class order (`certscd/constants.py`, without
"unchanged"); synonyms separated by commas, no spaces around the commas. The teacher's probability
of a class is the sum (default) or the maximum of its synonyms' probabilities.

`second_names.txt`: water, ground (non-vegetated ground surface), low vegetation, tree, building,
sports field. 

`hiucd_mini_names.txt`: the 9 Hi-UCD mini classes in the order of the release's readme (water ... woodland).
Written from the class names and the dataset paper only, before any Hi-UCD result, and not tuned
afterwards. The paper gives no definitions beyond two groups (natural: water, grassland, woodland, bare
land; artificial: building, greenhouse, road, bridge) and "other", a category it added for objects of
change found by comparing the years; "others" is therefore prompted as objects of construction work.
"tree" goes to woodland and "grass" to grass, as for SECOND.

`jl1_names.txt`: the 5 JL1 classes in the order of the label values (cropland, road, forest-grassland,
building, other). The release names no classes; the order was read from the labels before any VLM
result. Written from the class names, FoBa's list of change types and TaCo's
name for "other" (non-vegetated ground surface) only, and not tuned afterwards. Words shared with
earlier files go where they went there: "tree" and "grass" to the joined forest-grassland class,
"building,roof,house" as on SECOND and Hi-UCD mini. "other" takes SECOND's non-vegetated ground words
without the road words (road is its own class here), plus "construction site": FoBa's "other" is the
land taken out of farming that is neither road, building nor vegetation.
