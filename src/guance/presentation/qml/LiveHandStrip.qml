import QtQuick

Item {
    id: strip
    objectName: "liveHandStrip"
    required property var reading
    required property string previewUrl
    required property bool compact
    signal displayChanged()

    readonly property int count: reading.faces ? reading.faces.length : 0
    readonly property int gap: compact ? 2 : 4
    readonly property int desiredWidth: compact ? 20 : 31
    readonly property int capacity: Math.max(1, Math.floor((width + gap) / (desiredWidth + gap)))
    readonly property int columns: Math.max(1, Math.ceil(count / Math.max(1, Math.ceil(count / capacity))))
    readonly property int tileWidth: Math.max(1, Math.min(desiredWidth, Math.floor((width + gap) / columns - gap)))
    readonly property int tileHeight: compact ? 25 : 44
    readonly property int lift: compact ? 3 : 5
    readonly property color targetColor: Theme.dark ? "#84B8FF" : "#295FB5"
    readonly property color selectedColor: Theme.dark ? "#71DDAD" : "#08744C"
    implicitHeight: tiles.implicitHeight

    function visibleMarkers() {
        const targets = []
        const selected = []
        for (let i = 0; i < slots.count; ++i) {
            const tile = slots.itemAt(i)
            if (!tile || !tile.imageVisible)
                return null
            if (tile.targetVisible)
                targets.push(i + 1)
            if (tile.selectionVisible)
                selected.push(i + 1)
        }
        return slots.count === count && count > 0 ? {targets, selected} : null
    }

    Grid {
        id: tiles
        anchors.horizontalCenter: parent.horizontalCenter
        columns: strip.columns
        spacing: strip.gap
        Repeater {
            id: slots
            model: strip.count
            Item {
                id: slot
                required property int index
                objectName: "liveHandSlot-" + (index + 1)
                readonly property bool targeted: strip.reading.target_slots.includes(index + 1)
                readonly property bool raised: strip.reading.selected_slots.includes(index + 1)
                readonly property var corner: strip.reading.corners[index]
                readonly property var crop: strip.reading.crop_box
                readonly property bool imageVisible: faceImage.status === Image.Ready && faceImage.visible
                                                     && faceImage.width > 0 && faceImage.height > 0
                readonly property bool targetVisible: tile.visible && tile.border.width === 2
                readonly property bool selectionVisible: raisedOutline.visible
                onImageVisibleChanged: strip.displayChanged()
                onTargetVisibleChanged: strip.displayChanged()
                onSelectionVisibleChanged: strip.displayChanged()
                width: strip.tileWidth
                height: strip.tileHeight + strip.lift
                Accessible.role: Accessible.StaticText
                Accessible.name: "第 " + (index + 1) + " 位 " + strip.reading.faces[index]
                                 + (targeted ? " 目标" : "") + (raised ? " 已选" : "")
                Rectangle {
                    id: tile
                    y: slot.raised ? 0 : strip.lift
                    width: slot.width
                    height: strip.tileHeight
                    radius: 3
                    color: "#FFFEFC"
                    border.width: slot.targeted ? 2 : 1
                    border.color: slot.targeted ? strip.targetColor : Theme.line
                    Item {
                        anchors.centerIn: parent
                        // Every tile samples its own corner from the same masked PNG.
                        readonly property real zoom: slot.corner ? Math.min(
                            (tile.width - 6) / (slot.corner[2] - slot.corner[0]),
                            (tile.height - 6) / (slot.corner[3] - slot.corner[1])) : 0
                        width: slot.corner ? zoom * (slot.corner[2] - slot.corner[0]) : 0
                        height: slot.corner ? zoom * (slot.corner[3] - slot.corner[1]) : 0
                        clip: true
                        Image {
                            id: faceImage
                            objectName: "liveHandImage-" + (slot.index + 1)
                            source: strip.previewUrl
                            x: slot.corner ? (slot.crop[0] - slot.corner[0]) * parent.zoom : 0
                            y: slot.corner ? (slot.crop[1] - slot.corner[1]) * parent.zoom : 0
                            width: slot.corner ? (slot.crop[2] - slot.crop[0]) * parent.zoom : 0
                            height: slot.corner ? (slot.crop[3] - slot.crop[1]) * parent.zoom : 0
                            smooth: true
                        }
                    }
                    Rectangle {
                        id: raisedOutline
                        anchors.fill: parent
                        anchors.margins: slot.targeted ? 2 : 0
                        visible: slot.raised
                        color: "transparent"
                        border.color: strip.selectedColor
                        border.width: 2
                        radius: 2
                    }
                }
            }
        }
    }
}
