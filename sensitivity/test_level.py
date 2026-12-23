from check import checked_level
if not __debug__:raise RuntimeError('Enable assertions')
for level in range(6):assert checked_level(level)==level
for invalid in (-1,6,7,True,False,2.0,'3',None):
    try:checked_level(invalid)
    except ValueError:continue
    raise AssertionError(invalid)
print('checked six levels and eight malformed certificate values')
