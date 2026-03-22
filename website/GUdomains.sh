

echo "Cleaning up existing build..."
rm -rf Soccer-On-Ball-Decision-Making

# build website
echo "Building the website..."
quarto render

# Set Correct File Permissions
echo "Setting correct file permissions..."

find Soccer-On-Ball-Decision-Making -type f -exec chmod 644 {} \;

find Soccer-On-Ball-Decision-Making -type d -exec chmod 755 {} \;

# push to the Website
read -p "Do you want to push the website to your GU domains folder? (y/n): " answer

if [[ "$answer" == "y" || "$answer" == "Y" ]]; then
    echo "Pushing the website to the remote server..."
    scp -r Soccer-On-Ball-Decision-Making corcoran@corcoran.georgetown.domains:/home/corcoran/public_html/
    echo "Website successfully pushed!"
else
    echo "Skipping deployment."
fi